package com.valtan.visionskeleton

import android.content.Context
import android.util.Log
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.gpu.CompatibilityList
import org.tensorflow.lite.gpu.GpuDelegate
import java.io.Closeable
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel

/** A float output tensor with its shape. */
class Tensor(val shape: IntArray, val data: FloatArray)

/**
 * Wraps a LiteRT interpreter. Tries the GPU delegate first and falls back to the
 * CPU (XNNPACK) when the GPU is not supported or the model fails to compile on it.
 */
class TfliteModel(context: Context, assetName: String) : Closeable {

    private var gpuDelegate: GpuDelegate? = null
    val interpreter: Interpreter
    val accelerator: String

    /** Square input side in pixels. */
    val inputSize: Int
    /** True when the input is [1, 3, H, W], false for [1, H, W, 3]. */
    val channelsFirst: Boolean

    private val outputBuffers: List<ByteBuffer>
    private val outputShapes: List<IntArray>

    init {
        val model = loadAsset(context, assetName)
        var interp: Interpreter? = null
        var accel = "CPU"
        try {
            val compat = CompatibilityList()
            if (compat.isDelegateSupportedOnThisDevice) {
                val delegate = GpuDelegate(compat.bestOptionsForThisDevice)
                interp = Interpreter(model, Interpreter.Options().addDelegate(delegate))
                gpuDelegate = delegate
                accel = "GPU"
            }
        } catch (t: Throwable) {
            Log.w(TAG, "GPU delegate unavailable for $assetName, using CPU", t)
            gpuDelegate?.close()
            gpuDelegate = null
            interp = null
        }
        if (interp == null) {
            interp = Interpreter(model, Interpreter.Options().setNumThreads(4))
            accel = "CPU"
        }
        interpreter = interp
        accelerator = accel

        val inShape = interpreter.getInputTensor(0).shape()
        channelsFirst = inShape[1] == 3
        inputSize = if (channelsFirst) inShape[2] else inShape[1]

        outputShapes = (0 until interpreter.outputTensorCount).map { interpreter.getOutputTensor(it).shape() }
        outputBuffers = (0 until interpreter.outputTensorCount).map {
            ByteBuffer.allocateDirect(interpreter.getOutputTensor(it).numBytes()).order(ByteOrder.nativeOrder())
        }
    }

    fun run(input: ByteBuffer): List<Tensor> {
        input.rewind()
        val outputs = HashMap<Int, Any>()
        outputBuffers.forEachIndexed { i, b -> b.rewind(); outputs[i] = b }
        interpreter.runForMultipleInputsOutputs(arrayOf(input), outputs)
        return outputBuffers.mapIndexed { i, b ->
            b.rewind()
            val arr = FloatArray(b.capacity() / 4)
            b.asFloatBuffer().get(arr)
            Tensor(outputShapes[i], arr)
        }
    }

    override fun close() {
        interpreter.close()
        gpuDelegate?.close()
    }

    companion object {
        private const val TAG = "TfliteModel"

        private fun loadAsset(context: Context, name: String): MappedByteBuffer {
            context.assets.openFd(name).use { fd ->
                FileInputStream(fd.fileDescriptor).use { stream ->
                    return stream.channel.map(FileChannel.MapMode.READ_ONLY, fd.startOffset, fd.declaredLength)
                }
            }
        }
    }
}
