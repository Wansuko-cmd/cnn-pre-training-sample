package com.wsr.cnnpretraining

import com.wsr.knist.batch.Batch
import com.wsr.knist.batch.d1
import com.wsr.knist.batch.d2
import com.wsr.knist.batch.reduction.maxIndex
import com.wsr.knist.batch.unwrap
import com.wsr.knist.core.IOType
import com.wsr.knist.network.converter.Converter
import kotlinx.serialization.Serializable

@Serializable
data class HiraganaImageConverter(override val i: Int, override val j: Int) : Converter.D2<List<HiraganaData>>() {
    override fun encode(input: List<HiraganaData>): Batch<IOType.D2> {
        val numOfPixel = i * j
        val value = FloatArray(input.size * numOfPixel)
        input.forEachIndexed { b, data ->
            repeat(numOfPixel) { p -> value[b * numOfPixel + p] = (data.pixels[p].toInt() and 0xFF).toFloat() }
        }
        return Batch.d2(size = input.size, i = i, j = j, value = value)
    }

    override fun decode(input: Batch<IOType.D2>): List<HiraganaData> = error("入力専用")
}

@Serializable
data class HiraganaLabelConverter(override val i: Int) : Converter.D1<List<Int>>() {
    override fun encode(input: List<Int>): Batch<IOType.D1> {
        val value = FloatArray(input.size * i)
        input.forEachIndexed { b, label -> value[b * i + label] = 1f }
        return Batch.d1(size = input.size, i = i, value = value)
    }

    override fun decode(input: Batch<IOType.D1>): List<Int> = input.maxIndex().unwrap().map { it.toInt() }
}
