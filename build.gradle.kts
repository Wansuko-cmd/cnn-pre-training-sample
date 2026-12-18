plugins {
    application
    alias(libs.plugins.kotlin.jvm)
    alias(libs.plugins.kotlin.serialization)
    alias(libs.plugins.ktlint)
}

dependencies {
    implementation(libs.knist.network)
    implementation(libs.kotlin.coroutine)
    implementation(libs.kotlin.serialization.core)
}

application {
    mainClass.set("com.wsr.cnnpretraining.MainKt")
}
