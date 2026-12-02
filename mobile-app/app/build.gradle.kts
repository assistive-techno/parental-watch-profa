plugins {
    alias(libs.plugins.android.application)
    alias(libs.plugins.kotlin.android)
    alias(libs.plugins.kotlin.compose)
    alias(libs.plugins.ksp)
}

// Read secrets from mobile-app/.env so they are not hardcoded in source.
// Format: KEY=value, one per line. Blank lines and "#" comments are ignored.
val envFile = rootProject.file(".env")
val envVars: Map<String, String> = if (envFile.exists()) {
    envFile.readLines()
        .map { it.trim() }
        .filter { it.isNotEmpty() && !it.startsWith("#") && it.contains("=") }
        .associate { line ->
            val key = line.substringBefore("=").trim()
            val value = line.substringAfter("=").trim()
                .removeSurrounding("\"")
                .removeSurrounding("'")
            key to value
        }
} else {
    emptyMap()
}

fun envValue(name: String): String = envVars[name] ?: System.getenv(name) ?: ""

val youtubeApiKey = envValue("YOUTUBE_API_KEY")
if (youtubeApiKey.isBlank()) {
    logger.warn("WARNING: YOUTUBE_API_KEY is not set. Copy mobile-app/.env.example to mobile-app/.env and fill it in.")
}

// Backend URL is configuration, not a secret; keep a safe fallback so the app still builds.
val apiBaseUrl = envValue("API_BASE_URL").ifBlank { "http://103.30.195.155:8000/" }

android {
    namespace = "com.example.parental_watch"
    compileSdk = 35

    defaultConfig {
        applicationId = "com.example.parental_watch"
        minSdk = 26
        targetSdk = 35
        versionCode = 1
        versionName = "1.0"

        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"

        // Secrets injected from mobile-app/.env
        buildConfigField("String", "YOUTUBE_API_KEY", "\"$youtubeApiKey\"")
        buildConfigField("String", "API_BASE_URL", "\"$apiBaseUrl\"")
    }

    signingConfigs {
        create("release") {
            storeFile = file("../tontonaman-release.jks")
            storePassword = "tontonaman123"
            keyAlias = "tontonaman"
            keyPassword = "tontonaman123"
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            signingConfig = signingConfigs.getByName("release")
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
        }
    }
    lint {
        disable += "NullSafeMutableLiveData"
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_11
        targetCompatibility = JavaVersion.VERSION_11
    }
    kotlinOptions {
        jvmTarget = "11"
    }
    buildFeatures {
        compose = true
        buildConfig = true
    }
}

dependencies {
    implementation(libs.androidx.core.ktx)
    implementation(libs.androidx.lifecycle.runtime.ktx)
    implementation(libs.androidx.activity.compose)
    implementation(platform(libs.androidx.compose.bom))
    implementation(libs.androidx.compose.ui)
    implementation(libs.androidx.compose.ui.graphics)
    implementation(libs.androidx.compose.ui.tooling.preview)
    implementation(libs.androidx.compose.material3)
    // Using string dependency to ensure it is correctly resolved
    implementation("androidx.compose.material:material-icons-extended")
    implementation("androidx.compose.ui:ui-text-google-fonts:1.7.5")

    testImplementation(libs.junit)
    androidTestImplementation(libs.androidx.junit)
    androidTestImplementation(libs.androidx.espresso.core)
    androidTestImplementation(platform(libs.androidx.compose.bom))
    androidTestImplementation(libs.androidx.compose.ui.test.junit4)
    debugImplementation(libs.androidx.compose.ui.tooling)
    debugImplementation(libs.androidx.compose.ui.test.manifest)

    implementation("androidx.navigation:navigation-compose:2.8.4")
    implementation("androidx.room:room-runtime:2.6.1")
    implementation("androidx.room:room-ktx:2.6.1")
    ksp("androidx.room:room-compiler:2.6.1")
    implementation("com.squareup.retrofit2:retrofit:2.9.0")
    implementation("com.squareup.retrofit2:converter-gson:2.9.0")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.7.3")
    implementation("com.pierfrancescosoffritti.androidyoutubeplayer:core:13.0.0")
    // Coil untuk load thumbnail
    implementation("io.coil-kt:coil-compose:2.4.0")
    // Gson untuk serialize offensiveWords
    implementation("com.google.code.gson:gson:2.10.1")
    implementation("androidx.lifecycle:lifecycle-viewmodel-compose:2.8.0")
}