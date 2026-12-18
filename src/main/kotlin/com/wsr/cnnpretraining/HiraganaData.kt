package com.wsr.cnnpretraining

import java.io.DataInputStream
import java.io.File
import java.util.zip.GZIPInputStream

const val IMAGE_SIZE = 48
const val NUM_CLASSES = 71

class HiraganaData(val pixels: ByteArray, val label: Int)

sealed interface HiraganaDatasets {
    val dir: String

    fun read(split: String): List<HiraganaData> {
        val imagePath = "$dir/$split-images-idx3-ubyte.gz"
        val labelPath = "$dir/$split-labels-idx1-ubyte.gz"
        return DataInputStream(GZIPInputStream(File(imagePath).inputStream().buffered())).use { imgIn ->
            DataInputStream(GZIPInputStream(File(labelPath).inputStream().buffered())).use { lblIn ->
                imgIn.skipBytes(4)
                lblIn.skipBytes(4)

                val numOfImages = imgIn.readInt()
                val height = imgIn.readInt()
                val width = imgIn.readInt()
                val numOfLabels = lblIn.readInt()

                List(numOfImages) {
                    HiraganaData(
                        pixels = ByteArray(height * width).also { imgIn.readFully(it) },
                        label = lblIn.readUnsignedByte(),
                    )
                }
            }
        }
    }

    data object Typeface : HiraganaDatasets {
        override val dir = "data/hiragana73"

        fun train(): List<HiraganaData> = read("train")

        fun test(): List<HiraganaData> = read("test")
    }

    data object Handwriting : HiraganaDatasets {
        override val dir = "data/handwriting73_71"

        fun all(): List<HiraganaData> = read("all")
    }
}
