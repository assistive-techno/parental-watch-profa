package com.example.parental_watch.network

import com.example.parental_watch.BuildConfig
import retrofit2.Retrofit
import retrofit2.converter.gson.GsonConverterFactory

object YoutubeApiClient {

    private const val BASE_URL = "https://www.googleapis.com/youtube/v3/"
    val API_KEY: String = BuildConfig.YOUTUBE_API_KEY

    val apiService: YoutubeApiService by lazy {
        Retrofit.Builder()
            .baseUrl(BASE_URL)
            .addConverterFactory(GsonConverterFactory.create())
            .build()
            .create(YoutubeApiService::class.java)
    }
}
