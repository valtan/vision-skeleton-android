package com.valtan.visionskeleton

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import android.util.AttributeSet
import android.view.View
import kotlin.math.hypot
import kotlin.math.max

/** Everything drawn for one analysed frame, in upright image pixels. */
class FrameResult(
    val imageWidth: Int,
    val imageHeight: Int,
    val mirrored: Boolean,
    val segments: List<Segment>,
    val poses: List<Pose>,
    /** How far the phone is turned clockwise from portrait; labels are drawn upright for it. */
    val deviceRotation: Int = 0,
)

class OverlayView @JvmOverloads constructor(
    context: Context, attrs: AttributeSet? = null,
) : View(context, attrs) {

    @Volatile private var result: FrameResult? = null

    private val density = resources.displayMetrics.density

    private val outlinePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 3f * density
        strokeCap = Paint.Cap.ROUND
    }
    private val labelBg = Paint(Paint.ANTI_ALIAS_FLAG)
    private val labelText = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.BLACK
        textSize = 13f * density
        isFakeBoldText = true
    }
    private val boneFill = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.FILL }
    private val boneEdge = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 1.5f * density
        color = Color.WHITE
        strokeJoin = Paint.Join.ROUND
    }
    private val jointPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 2f * density
        color = Color.WHITE
    }
    private val path = Path()
    private var scratch = FloatArray(0)

    fun show(r: FrameResult) {
        result = r
        postInvalidate()
    }

    fun clear() {
        result = null
        postInvalidate()
    }

    // Same mapping as PreviewView's FILL_CENTER.
    private var scale = 1f
    private var offX = 0f
    private var offY = 0f
    private var mirror = false

    private fun mx(x: Float): Float { val v = x * scale + offX; return if (mirror) width - v else v }
    private fun my(y: Float) = y * scale + offY

    override fun onDraw(canvas: Canvas) {
        val r = result ?: return
        scale = max(width.toFloat() / r.imageWidth, height.toFloat() / r.imageHeight)
        offX = (width - r.imageWidth * scale) / 2f
        offY = (height - r.imageHeight * scale) / 2f
        mirror = r.mirrored

        for (s in r.segments) drawSegment(canvas, s, r.deviceRotation)
        for (p in r.poses) drawSkeleton(canvas, p)
    }

    private fun drawSegment(canvas: Canvas, s: Segment, rotation: Int) {
        val color = classColor(s.classId)
        if (scratch.size < s.outline.size) scratch = FloatArray(s.outline.size)
        for (i in s.outline.indices step 2) {
            scratch[i] = mx(s.outline[i])
            scratch[i + 1] = my(s.outline[i + 1])
        }
        // A dark under-stroke keeps the colored line readable on bright backgrounds.
        outlinePaint.color = 0x88000000.toInt()
        outlinePaint.strokeWidth = 5f * density
        canvas.drawLines(scratch, 0, s.outline.size, outlinePaint)
        outlinePaint.color = color
        outlinePaint.strokeWidth = 3f * density
        canvas.drawLines(scratch, 0, s.outline.size, outlinePaint)

        val text = "${labelFor(s.classId)} ${(s.score * 100).toInt()}%"
        val tw = labelText.measureText(text)
        val pad = 4f * density
        labelBg.color = color
        canvas.save()
        val left: Float
        val top: Float
        if (rotation == 0) {
            left = if (mirror) mx(s.box.right) else mx(s.box.left)
            top = my(s.box.top)
        } else {
            // Turn the label so it reads upright however the phone is held.
            left = mx(s.anchorX)
            top = my(s.anchorY)
            canvas.rotate(if (mirror) rotation.toFloat() else -rotation.toFloat(), left, top)
        }
        val rect = RectF(left, top - labelText.textSize - 2 * pad, left + tw + 2 * pad, top)
        if (rotation == 0 && rect.top < 0) rect.offset(0f, -rect.top)
        canvas.drawRoundRect(rect, pad, pad, labelBg)
        canvas.drawText(text, rect.left + pad, rect.bottom - pad - labelText.descent(), labelText)
        canvas.restore()
    }

    private fun drawSkeleton(canvas: Canvas, p: Pose) {
        val kp = p.keypoints
        fun ok(i: Int) = i >= 0 && kp[3 * i + 2] >= KP_CONF

        // Virtual joints: pelvis (between hips) and chest (between shoulders), like an armature root.
        val pelvis = midpoint(kp, L_HIP, R_HIP)
        val chest = midpoint(kp, L_SHOULDER, R_SHOULDER)

        fun pt(i: Int): FloatArray? = when (i) {
            PELVIS -> pelvis
            CHEST -> chest
            else -> if (ok(i)) floatArrayOf(kp[3 * i], kp[3 * i + 1]) else null
        }

        val joints = HashSet<Int>()
        for (bone in BONES) {
            val a = pt(bone.from) ?: continue
            val b = pt(bone.to) ?: continue
            drawBone(canvas, mx(a[0]), my(a[1]), mx(b[0]), my(b[1]), bone.side)
            joints.add(bone.from); joints.add(bone.to)
        }
        for (j in joints) {
            val q = pt(j) ?: continue
            jointPaint.color = Color.WHITE
            canvas.drawCircle(mx(q[0]), my(q[1]), 4f * density, jointPaint)
        }
    }

    /** Blender-style octahedral bone: wide near the head joint, tapering to the tail. */
    private fun drawBone(canvas: Canvas, ax: Float, ay: Float, bx: Float, by: Float, side: Side) {
        val dx = bx - ax
        val dy = by - ay
        val len = hypot(dx, dy)
        if (len < 2f) return
        val w = (len * 0.12f).coerceIn(3f * density, 14f * density)
        val nx = -dy / len * w
        val ny = dx / len * w
        val cx = ax + dx * 0.15f
        val cy = ay + dy * 0.15f
        path.reset()
        path.moveTo(ax, ay)
        path.lineTo(cx + nx, cy + ny)
        path.lineTo(bx, by)
        path.lineTo(cx - nx, cy - ny)
        path.close()
        boneFill.color = side.color
        canvas.drawPath(path, boneFill)
        canvas.drawPath(path, boneEdge)
    }

    private fun midpoint(kp: FloatArray, a: Int, b: Int): FloatArray? {
        if (kp[3 * a + 2] < KP_CONF || kp[3 * b + 2] < KP_CONF) return null
        return floatArrayOf((kp[3 * a] + kp[3 * b]) / 2f, (kp[3 * a + 1] + kp[3 * b + 1]) / 2f)
    }

    enum class Side(val color: Int) {
        LEFT(0xCC2E9BFF.toInt()),   // blue, like Blender's .L
        RIGHT(0xCCFF6A2E.toInt()),  // orange, like Blender's .R
        CENTER(0xCC7CFC6A.toInt()), // green spine/head
    }

    private class Bone(val from: Int, val to: Int, val side: Side)

    companion object {
        private const val KP_CONF = 0.5f

        // COCO keypoint indices.
        private const val NOSE = 0
        private const val L_EYE = 1; private const val R_EYE = 2
        private const val L_EAR = 3; private const val R_EAR = 4
        private const val L_SHOULDER = 5; private const val R_SHOULDER = 6
        private const val L_ELBOW = 7; private const val R_ELBOW = 8
        private const val L_WRIST = 9; private const val R_WRIST = 10
        private const val L_HIP = 11; private const val R_HIP = 12
        private const val L_KNEE = 13; private const val R_KNEE = 14
        private const val L_ANKLE = 15; private const val R_ANKLE = 16
        private const val PELVIS = 100
        private const val CHEST = 101

        // Parent -> child, as an armature hierarchy rooted at the pelvis.
        private val BONES = listOf(
            Bone(PELVIS, CHEST, Side.CENTER),
            Bone(CHEST, NOSE, Side.CENTER),
            Bone(NOSE, L_EYE, Side.LEFT), Bone(L_EYE, L_EAR, Side.LEFT),
            Bone(NOSE, R_EYE, Side.RIGHT), Bone(R_EYE, R_EAR, Side.RIGHT),
            Bone(CHEST, L_SHOULDER, Side.LEFT), Bone(L_SHOULDER, L_ELBOW, Side.LEFT), Bone(L_ELBOW, L_WRIST, Side.LEFT),
            Bone(CHEST, R_SHOULDER, Side.RIGHT), Bone(R_SHOULDER, R_ELBOW, Side.RIGHT), Bone(R_ELBOW, R_WRIST, Side.RIGHT),
            Bone(PELVIS, L_HIP, Side.LEFT), Bone(L_HIP, L_KNEE, Side.LEFT), Bone(L_KNEE, L_ANKLE, Side.LEFT),
            Bone(PELVIS, R_HIP, Side.RIGHT), Bone(R_HIP, R_KNEE, Side.RIGHT), Bone(R_KNEE, R_ANKLE, Side.RIGHT),
        )
    }
}
