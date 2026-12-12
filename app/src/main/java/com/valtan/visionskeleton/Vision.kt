package com.valtan.visionskeleton

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min

/** Maps model-input pixels back to the upright camera image. */
class Letterbox(val scale: Float, val padX: Float, val padY: Float) {
    fun toImageX(x: Float) = (x - padX) / scale
    fun toImageY(y: Float) = (y - padY) / scale
}

/** Resizes an upright frame into a square, gray-padded model input. */
class Preprocessor(val size: Int, private val channelsFirst: Boolean) {
    private val canvasBitmap = Bitmap.createBitmap(size, size, Bitmap.Config.ARGB_8888)
    private val canvas = Canvas(canvasBitmap)
    private val pixels = IntArray(size * size)
    private val paint = Paint(Paint.FILTER_BITMAP_FLAG)
    val buffer: ByteBuffer = ByteBuffer.allocateDirect(size * size * 3 * 4).order(ByteOrder.nativeOrder())

    fun process(frame: Bitmap): Letterbox {
        val scale = min(size.toFloat() / frame.width, size.toFloat() / frame.height)
        val w = frame.width * scale
        val h = frame.height * scale
        val padX = (size - w) / 2f
        val padY = (size - h) / 2f
        canvas.drawColor(Color.rgb(114, 114, 114))
        canvas.drawBitmap(frame, null, RectF(padX, padY, padX + w, padY + h), paint)
        canvasBitmap.getPixels(pixels, 0, size, 0, 0, size, size)

        buffer.rewind()
        val fb = buffer.asFloatBuffer()
        val plane = size * size
        if (channelsFirst) {
            for (i in 0 until plane) {
                val p = pixels[i]
                fb.put(i, ((p shr 16) and 0xFF) / 255f)
                fb.put(plane + i, ((p shr 8) and 0xFF) / 255f)
                fb.put(2 * plane + i, (p and 0xFF) / 255f)
            }
        } else {
            for (i in 0 until plane) {
                val p = pixels[i]
                fb.put(3 * i, ((p shr 16) and 0xFF) / 255f)
                fb.put(3 * i + 1, ((p shr 8) and 0xFF) / 255f)
                fb.put(3 * i + 2, (p and 0xFF) / 255f)
            }
        }
        return Letterbox(scale, padX, padY)
    }
}

/** Reads a [1, C, N] or [1, N, C] prediction tensor (C = values per candidate). */
private class Predictions(t: Tensor) {
    private val data = t.data
    private val channelsFirst = t.shape[1] < t.shape[2]
    val channels = if (channelsFirst) t.shape[1] else t.shape[2]
    val count = if (channelsFirst) t.shape[2] else t.shape[1]
    operator fun get(c: Int, i: Int): Float =
        if (channelsFirst) data[c * count + i] else data[i * channels + c]
}

/** One segmented object. [outline] holds line segments (x0,y0,x1,y1,...) in image pixels. */
class Segment(val classId: Int, val label: String, val score: Float, val box: RectF, val outline: FloatArray) {
    /** Where the label goes: the object's top-left corner as seen upright in the world. */
    var anchorX = box.left
    var anchorY = box.top
}

/** One person. [keypoints] holds x,y,confidence triples in image pixels. */
class Pose(val score: Float, val box: RectF, val keypoints: FloatArray)

private class Candidate(val index: Int, val classId: Int, val score: Float, val box: RectF)

private fun iou(a: RectF, b: RectF): Float {
    val ix = max(0f, min(a.right, b.right) - max(a.left, b.left))
    val iy = max(0f, min(a.bottom, b.bottom) - max(a.top, b.top))
    val inter = ix * iy
    val union = a.width() * a.height() + b.width() * b.height() - inter
    return if (union <= 0f) 0f else inter / union
}

private fun nms(cands: List<Candidate>, iouThreshold: Float, maxDet: Int, classAgnostic: Boolean = false): List<Candidate> {
    val sorted = cands.sortedByDescending { it.score }
    val kept = ArrayList<Candidate>()
    for (c in sorted) {
        if (kept.size >= maxDet) break
        if (kept.none { (classAgnostic || it.classId == c.classId) && iou(it.box, c.box) > iouThreshold }) kept.add(c)
    }
    return kept
}

/**
 * Collects candidates whose score passes [threshold]. Boxes come out in model-input
 * pixels whether the model emits normalized (0..1) or pixel coordinates.
 */
private fun collect(
    p: Predictions, numClasses: Int, inputSize: Int, threshold: Float, compact: Boolean = false,
): Pair<List<Candidate>, Float> {
    val raw = ArrayList<Candidate>()
    var maxCoord = 0f
    for (i in 0 until p.count) {
        var best = 0f
        var cls = 0
        if (compact) {
            // Compact export: channel 4 = best score, channel 5 = its class index.
            best = p[4, i]
            cls = p[5, i].toInt()
        } else {
            for (c in 0 until numClasses) {
                val s = p[4 + c, i]
                if (s > best) { best = s; cls = c }
            }
        }
        if (best < threshold) continue
        val cx = p[0, i]; val cy = p[1, i]; val w = p[2, i]; val h = p[3, i]
        maxCoord = max(maxCoord, max(cx, cy))
        raw.add(Candidate(i, cls, best, RectF(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)))
    }
    val k = if (maxCoord <= 2f) inputSize.toFloat() else 1f
    if (k != 1f) raw.forEach { it.box.set(it.box.left * k, it.box.top * k, it.box.right * k, it.box.bottom * k) }
    return raw to k
}

private fun sigmoid(x: Float) = 1f / (1f + exp(-x))

/** Instance segmentation decoder for YOLO-seg style outputs (boxes + classes + 32 mask coefficients). */
class SegDecoder(
    private val scoreThreshold: Float = 0.3f,
    private val iouThreshold: Float = 0.5f,
    private val maxDet: Int = 20,
    /** Large vocabularies have many synonyms, so one box per object regardless of class. */
    private val classAgnostic: Boolean = false,
) {
    fun decode(outputs: List<Tensor>, inputSize: Int, lb: Letterbox, labels: (Int) -> String): List<Segment> {
        val predTensor = outputs.first { it.shape.size == 3 }
        val proto = outputs.first { it.shape.size == 4 }
        val p = Predictions(predTensor)

        // Proto is [1, 32, P, P] or [1, P, P, 32].
        val protoCf = proto.shape[1] < proto.shape[3]
        val nm = if (protoCf) proto.shape[1] else proto.shape[3]
        val ph = if (protoCf) proto.shape[2] else proto.shape[1]
        val pw = if (protoCf) proto.shape[3] else proto.shape[2]
        // Compact exports carry [box, score, class, coefs]; standard ones [box, class scores..., coefs].
        val compact = p.channels == 4 + 2 + nm
        val numClasses = if (compact) 1 else p.channels - 4 - nm
        val coefOffset = if (compact) 6 else 4 + numClasses

        val (cands, _) = collect(p, numClasses, inputSize, scoreThreshold, compact)
        val kept = nms(cands, iouThreshold, maxDet, classAgnostic)

        val coef = FloatArray(nm)
        val grid = FloatArray(pw * ph)
        val sx = inputSize.toFloat() / pw
        val sy = inputSize.toFloat() / ph
        return kept.map { c ->
            for (k in 0 until nm) coef[k] = p[coefOffset + k, c.index]
            // Mask region in proto cells, one cell of margin so contours close at the box edge.
            val x0 = max(0, (c.box.left / sx).toInt() - 1)
            val y0 = max(0, (c.box.top / sy).toInt() - 1)
            val x1 = min(pw - 1, (c.box.right / sx).toInt() + 1)
            val y1 = min(ph - 1, (c.box.bottom / sy).toInt() + 1)
            val bl = c.box.left / sx; val br = c.box.right / sx
            val bt = c.box.top / sy; val bb = c.box.bottom / sy
            for (y in y0..y1) for (x in x0..x1) {
                val inside = x + 0.5f >= bl && x + 0.5f <= br && y + 0.5f >= bt && y + 0.5f <= bb
                grid[y * pw + x] = if (!inside) 0f else {
                    var v = 0f
                    if (protoCf) {
                        for (k in 0 until nm) v += coef[k] * proto.data[(k * ph + y) * pw + x]
                    } else {
                        val base = (y * pw + x) * nm
                        for (k in 0 until nm) v += coef[k] * proto.data[base + k]
                    }
                    sigmoid(v)
                }
            }
            val segs = MarchingSquares.trace(grid, pw, x0, y0, x1, y1, 0.5f)
            // Proto cell centers -> model input pixels -> image pixels.
            for (i in segs.indices step 2) {
                segs[i] = lb.toImageX((segs[i] + 0.5f) * sx)
                segs[i + 1] = lb.toImageY((segs[i + 1] + 0.5f) * sy)
            }
            Segment(c.classId, labels(c.classId), c.score, toImage(c.box, lb), segs)
        }
    }
}

/** Pose decoder for YOLO-pose style outputs (box + person score + K keypoints x,y,conf). */
class PoseDecoder(
    private val scoreThreshold: Float = 0.4f,
    private val iouThreshold: Float = 0.5f,
    private val maxDet: Int = 10,
) {
    fun decode(outputs: List<Tensor>, inputSize: Int, lb: Letterbox): List<Pose> {
        val p = Predictions(outputs.first { it.shape.size == 3 })
        val nk = (p.channels - 5) / 3
        val (cands, k) = collect(p, 1, inputSize, scoreThreshold)
        return nms(cands, iouThreshold, maxDet).map { c ->
            val kp = FloatArray(nk * 3)
            for (j in 0 until nk) {
                kp[3 * j] = lb.toImageX(p[5 + 3 * j, c.index] * k)
                kp[3 * j + 1] = lb.toImageY(p[6 + 3 * j, c.index] * k)
                kp[3 * j + 2] = p[7 + 3 * j, c.index]
            }
            Pose(c.score, toImage(c.box, lb), kp)
        }
    }
}

private fun toImage(b: RectF, lb: Letterbox) =
    RectF(lb.toImageX(b.left), lb.toImageY(b.top), lb.toImageX(b.right), lb.toImageY(b.bottom))

/** Turns a probability grid into iso-contour line segments (sub-cell accurate). */
object MarchingSquares {
    fun trace(g: FloatArray, stride: Int, x0: Int, y0: Int, x1: Int, y1: Int, t: Float): FloatArray {
        val out = FloatList()
        for (y in y0 until y1) for (x in x0 until x1) {
            val a = g[y * stride + x]          // top-left
            val b = g[y * stride + x + 1]      // top-right
            val c = g[(y + 1) * stride + x + 1] // bottom-right
            val d = g[(y + 1) * stride + x]    // bottom-left
            val ia = a > t; val ib = b > t; val ic = c > t; val id = d > t
            val top = ia != ib; val right = ib != ic; val bottom = id != ic; val left = ia != id
            val n = (if (top) 1 else 0) + (if (right) 1 else 0) + (if (bottom) 1 else 0) + (if (left) 1 else 0)
            if (n == 0) continue
            val tx = x + f(a, b, t); val ty = y.toFloat()
            val rx = (x + 1).toFloat(); val ry = y + f(b, c, t)
            val bx = x + f(d, c, t); val by = (y + 1).toFloat()
            val lx = x.toFloat(); val ly = y + f(a, d, t)
            if (n == 2) {
                val pts = ArrayList<Float>(4)
                if (top) { pts.add(tx); pts.add(ty) }
                if (right) { pts.add(rx); pts.add(ry) }
                if (bottom) { pts.add(bx); pts.add(by) }
                if (left) { pts.add(lx); pts.add(ly) }
                out.add(pts[0], pts[1], pts[2], pts[3])
            } else {
                // Saddle: use the cell center to decide which diagonal is connected.
                val center = (a + b + c + d) / 4f > t
                if (center == ia) {
                    out.add(tx, ty, rx, ry); out.add(lx, ly, bx, by)
                } else {
                    out.add(lx, ly, tx, ty); out.add(rx, ry, bx, by)
                }
            }
        }
        return out.toArray()
    }

    private fun f(v1: Float, v2: Float, t: Float): Float {
        val d = v2 - v1
        return if (d == 0f) 0.5f else ((t - v1) / d).coerceIn(0f, 1f)
    }

    private class FloatList {
        private var a = FloatArray(256)
        private var n = 0
        fun add(x0: Float, y0: Float, x1: Float, y1: Float) {
            if (n + 4 > a.size) a = a.copyOf(a.size * 2)
            a[n++] = x0; a[n++] = y0; a[n++] = x1; a[n++] = y1
        }
        fun toArray() = a.copyOf(n)
    }
}

/** Stable, well separated color per class id. */
fun classColor(id: Int): Int {
    val hue = (id * 137.508f) % 360f
    return Color.HSVToColor(floatArrayOf(hue, 0.85f, 1f))
}

/**
 * Maps points from a frame rotated clockwise by [degrees] (what the models saw, upright
 * in the world) back to the unrotated frame of size [w] x [h] (what the screen shows).
 */
class FrameRotation(private val degrees: Int, private val w: Int, private val h: Int) {
    fun x(xr: Float, yr: Float): Float = when (degrees) {
        90 -> yr
        180 -> w - xr
        270 -> w - yr
        else -> xr
    }
    fun y(xr: Float, yr: Float): Float = when (degrees) {
        90 -> h - xr
        180 -> h - yr
        270 -> xr
        else -> yr
    }

    private fun mapPairs(a: FloatArray, stride: Int) {
        for (i in 0 until a.size / stride) {
            val xr = a[i * stride]; val yr = a[i * stride + 1]
            a[i * stride] = x(xr, yr); a[i * stride + 1] = y(xr, yr)
        }
    }

    private fun mapBox(b: RectF) {
        val x0 = x(b.left, b.top); val y0 = y(b.left, b.top)
        val x1 = x(b.right, b.bottom); val y1 = y(b.right, b.bottom)
        b.set(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
    }

    fun apply(s: Segment) {
        if (degrees == 0) return
        val ax = x(s.box.left, s.box.top); val ay = y(s.box.left, s.box.top)
        mapPairs(s.outline, 2)
        mapBox(s.box)
        s.anchorX = ax; s.anchorY = ay
    }

    fun apply(p: Pose) {
        if (degrees == 0) return
        mapPairs(p.keypoints, 3)
        mapBox(p.box)
    }
}
