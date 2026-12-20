package com.wsr.cnnpretraining

import com.wsr.knist.Backend
import com.wsr.knist.base.KotlinBackend
import com.wsr.knist.batch.reduction.average.batchAverage
import com.wsr.knist.batch.shape.toBatch
import com.wsr.knist.core.unwrap
import com.wsr.knist.cpu.loadCPUBackend
import com.wsr.knist.network.Network
import com.wsr.knist.network.NetworkSerializer
import com.wsr.knist.network.create
import com.wsr.knist.network.initializer.He
import com.wsr.knist.network.optimizer.Scheduler
import com.wsr.knist.network.optimizer.adam.AdamW
import com.wsr.knist.network.output.softmax.softmaxWithLoss
import com.wsr.knist.network.port
import com.wsr.knist.network.process.compute.affine.affine
import com.wsr.knist.network.process.compute.bias.d1.bias
import com.wsr.knist.network.process.compute.bias.d3.bias
import com.wsr.knist.network.process.compute.conv.convD2
import com.wsr.knist.network.process.compute.function.relu.reLU
import com.wsr.knist.network.process.compute.norm.layer.d1.layerNorm
import com.wsr.knist.network.process.compute.norm.layer.d2.layerNorm
import com.wsr.knist.network.process.compute.pool.maxPool
import com.wsr.knist.network.process.reshape.reshape.reshapeToD1
import com.wsr.knist.network.process.reshape.reshape.reshapeToD3
import java.io.File
import kotlin.random.Random
import kotlinx.coroutines.runBlocking

private const val SEED = 0

private const val PRETRAIN = true
private const val PRETRAIN_FILE = "src/main/resources/network-$SEED.cbor"

// 事前学習
private const val PRETRAIN_EPOCHS = 10
private const val PRETRAIN_BATCH_SIZE = 256
private const val PRETRAIN_LEARNING_RATE = 0.001f

private const val MAX_UPDATE_COUNT = 5000
private const val BATCH_SIZE = 32
private const val LEARNING_RATE = 0.001f

private const val TRAIN_IMAGE_COUNT = 1
private const val TRAIN_THRESHOLD = 0.001f

private typealias HiraganaNetwork = Network.Src1.Sink1<List<HiraganaData>, List<Int>>

fun main() = runBlocking {
    Backend.set(loadCPUBackend(fallback = KotlinBackend))
    // モデルの保存(toCbor)のために、自作のConverterを登録する
    NetworkSerializer.apply {
        register(HiraganaImageConverter::class)
        register(HiraganaLabelConverter::class)
    }

    val network: HiraganaNetwork = when {
        // 事前学習なし
        !PRETRAIN -> createNetwork(rate = LEARNING_RATE)

        // 事前学習あり(キャッシュあり)
        File(PRETRAIN_FILE).exists() -> {
            File(PRETRAIN_FILE)
                .inputStream()
                .use { HiraganaNetwork.fromCbor<List<HiraganaData>, List<Int>>(it.readBytes()) }
                .replace(
                    condition = { true },
                    optimizer = AdamW(scheduler = Scheduler.Fix(LEARNING_RATE)),
                )
        }

        // 事前学習なし(キャッシュなし)
        else -> {
            val network = createNetwork(rate = PRETRAIN_LEARNING_RATE)
            val preTrain = HiraganaDatasets.Typeface.train()
            val preTest = HiraganaDatasets.Typeface.test()
            println("事前学習: train=${preTrain.size} test=${preTest.size}")

            val random = Random(SEED)
            repeat(PRETRAIN_EPOCHS) { epoch ->
                val loss = preTrain.shuffled(random).chunked(PRETRAIN_BATCH_SIZE)
                    .map { data -> network.train(input = data, label = data.map { it.label }) }
                    .toBatch().batchAverage().unwrap()
                println("ep=${epoch + 1}/$PRETRAIN_EPOCHS loss=$loss")
            }
            println("事前学習: acc=${network.accuracy(preTest)}%")

            File(PRETRAIN_FILE)
                .apply { parentFile.mkdirs() }
                .outputStream()
                .use { it.write(network.toCbor()) }

            network.replace(
                condition = { true },
                optimizer = AdamW(scheduler = Scheduler.Fix(LEARNING_RATE)),
            )
        }
    }

    // 24 = train=TRAIN_SIZE, dev=4, test=4に分割
    val groups = HiraganaDatasets.Handwriting.all()
        .groupBy { it.label }.values
        .map { it.shuffled(Random(0)) }
    val train = groups.flatMap { it.slice(0 until TRAIN_IMAGE_COUNT) }
    val dev = groups.flatMap { it.slice(16 until 20) }
    val test = groups.flatMap { it.slice(20 until 24) }

    println("手書き: train=${train.size} dev=${dev.size} test=${test.size}")
    println("学習前: dev=${network.accuracy(dev)}%")

    val random = Random(SEED)
    var update = 0
    while (true) {
        val loss = train.shuffled(random).chunked(BATCH_SIZE)
            .map { data -> network.train(input = data, label = data.map { it.label }) }
            .toBatch()
            .also { update += it.size }
            .batchAverage().unwrap()

        println("update=$update/$MAX_UPDATE_COUNT loss=$loss dev=${network.accuracy(dev)}% test=${network.accuracy(test)}%")
        if (loss <= TRAIN_THRESHOLD || update >= MAX_UPDATE_COUNT) break
    }

    println("dev=${network.accuracy(dev)}% test=${network.accuracy(test)}")
}

private fun createNetwork(rate: Float) = Network.create(
    port = port(HiraganaImageConverter(IMAGE_SIZE, IMAGE_SIZE)),
    optimizer = AdamW(scheduler = Scheduler.Fix(rate)),
    initializer = He(seed = SEED),
) { input ->
    input
        .layerNorm()
        .reshapeToD3(i = 1, j = IMAGE_SIZE, k = IMAGE_SIZE)
        .convD2(filter = 16, kernel = 5, padding = 2).bias(axis = 0).reLU().maxPool(size = 2)
        .convD2(filter = 32, kernel = 3, padding = 1).bias(axis = 0).reLU().maxPool(size = 2)
        .reshapeToD1()
        .layerNorm()
        .affine(neuron = 128).bias().reLU()
        .affine(neuron = NUM_CLASSES)
        .softmaxWithLoss(converter = { HiraganaLabelConverter(NUM_CLASSES) })
}

private suspend fun HiraganaNetwork.accuracy(data: List<HiraganaData>): Float = correct(data) * 100f / data.size

private suspend fun HiraganaNetwork.correct(data: List<HiraganaData>): Int = data.chunked(1024).sumOf { chunk ->
    val predicted = expect(chunk)
    chunk.indices.count { predicted[it] == chunk[it].label }
}
