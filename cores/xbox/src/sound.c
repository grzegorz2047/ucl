/*
 * The part of AAudio in compat/aaudio/AAudio.h: 16-bit PCM played by a thread that asks the callback
 * for more. On Windows through WASAPI, elsewhere into nothing at the right speed.
 */
#ifdef _WIN32
#define COBJMACROS
#define INITGUID
#include <windows.h>

#include <audioclient.h>
#include <mmdeviceapi.h>
#endif

#include <aaudio/AAudio.h>

#include <pthread.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

struct AAudioStreamBuilder {
    int32_t rate, channels, frames;
    AAudioStream_dataCallback data;
    AAudioStream_errorCallback error;
    void *data_user, *error_user;
};

struct AAudioStream {
    AAudioStreamBuilder with;
    pthread_t thread;
    bool running, started, ending;
    int16_t *piece;    /* one callback's */
    int32_t piece_left; /* its frames not played yet, those at its end */
#ifdef _WIN32
    IAudioClient *client;
    IAudioRenderClient *render;
    HANDLE wanted;
    UINT32 buffer;
#endif
};

aaudio_result_t AAudio_createStreamBuilder(AAudioStreamBuilder **builder)
{
    *builder = calloc(1, sizeof(**builder));
    return *builder ? AAUDIO_OK : AAUDIO_ERROR_NO_MEMORY;
}

void AAudioStreamBuilder_setSampleRate(AAudioStreamBuilder *builder, int32_t rate)
{
    builder->rate = rate;
}

void AAudioStreamBuilder_setChannelCount(AAudioStreamBuilder *builder, int32_t channels)
{
    builder->channels = channels;
}

/* There is one of each. */
void AAudioStreamBuilder_setFormat(AAudioStreamBuilder *builder, int32_t format)
{
    (void)builder, (void)format;
}

void AAudioStreamBuilder_setPerformanceMode(AAudioStreamBuilder *builder, int32_t mode)
{
    (void)builder, (void)mode;
}

void AAudioStreamBuilder_setFramesPerDataCallback(AAudioStreamBuilder *builder, int32_t frames)
{
    builder->frames = frames;
}

void AAudioStreamBuilder_setDataCallback(AAudioStreamBuilder *builder, AAudioStream_dataCallback callback, void *user)
{
    builder->data = callback;
    builder->data_user = user;
}

void AAudioStreamBuilder_setErrorCallback(AAudioStreamBuilder *builder, AAudioStream_errorCallback callback, void *user)
{
    builder->error = callback;
    builder->error_user = user;
}

aaudio_result_t AAudioStreamBuilder_delete(AAudioStreamBuilder *builder)
{
    free(builder);
    return AAUDIO_OK;
}

const char *AAudio_convertResultToText(aaudio_result_t result)
{
    switch (result) {
    case AAUDIO_OK: return "ok";
    case AAUDIO_ERROR_DISCONNECTED: return "the device is gone";
    case AAUDIO_ERROR_UNAVAILABLE: return "no device";
    case AAUDIO_ERROR_NO_MEMORY: return "no memory";
    default: return "error";
    }
}

#ifdef _WIN32

/* The device may want other numbers of frames than the callback gives. */
static void fill(AAudioStream *stream, int16_t *out, UINT32 frames)
{
    const int32_t channels = stream->with.channels;
    while (frames) {
        if (!stream->piece_left) {
            stream->with.data(stream, stream->with.data_user, stream->piece, stream->with.frames);
            stream->piece_left = stream->with.frames;
        }
        const UINT32 now = frames < (UINT32)stream->piece_left ? frames : (UINT32)stream->piece_left;
        memcpy(out, stream->piece + (stream->with.frames - stream->piece_left) * channels,
               now * (size_t)channels * sizeof(*out));
        out += now * (size_t)channels;
        stream->piece_left -= (int32_t)now;
        frames -= now;
    }
}

static HRESULT play(AAudioStream *stream)
{
    while (!__atomic_load_n(&stream->ending, __ATOMIC_ACQUIRE)) {
        WaitForSingleObject(stream->wanted, 100);
        if (!__atomic_load_n(&stream->running, __ATOMIC_ACQUIRE)) {
            continue;
        }
        UINT32 queued;
        HRESULT result = IAudioClient_GetCurrentPadding(stream->client, &queued);
        if (FAILED(result)) {
            return result;
        }
        /* What is queued is what the sound lags behind: no more than the device needs. */
        const UINT32 want = 2 * (UINT32)stream->with.frames, most = want < stream->buffer ? want : stream->buffer;
        const UINT32 frames = queued < most ? most - queued : 0;
        BYTE *out;
        if (!frames) {
            continue;
        }
        result = IAudioRenderClient_GetBuffer(stream->render, frames, &out);
        if (FAILED(result)) {
            return result;
        }
        fill(stream, (int16_t *)out, frames);
        IAudioRenderClient_ReleaseBuffer(stream->render, frames, 0);
    }
    return S_OK;
}

static HRESULT open_device(AAudioStream *stream)
{
    IMMDeviceEnumerator *devices = NULL;
    IMMDevice *device = NULL;
    HRESULT result = CoCreateInstance(&CLSID_MMDeviceEnumerator, NULL, CLSCTX_ALL, &IID_IMMDeviceEnumerator, (void **)&devices);
    if (SUCCEEDED(result)) {
        result = IMMDeviceEnumerator_GetDefaultAudioEndpoint(devices, eRender, eConsole, &device);
        IMMDeviceEnumerator_Release(devices);
    }
    if (SUCCEEDED(result)) {
        result = IMMDevice_Activate(device, &IID_IAudioClient, CLSCTX_ALL, NULL, (void **)&stream->client);
        IMMDevice_Release(device);
    }
    const WORD block = (WORD)(stream->with.channels * 2);
    const WAVEFORMATEX format = {
        .wFormatTag = WAVE_FORMAT_PCM,
        .nChannels = (WORD)stream->with.channels,
        .nSamplesPerSec = (DWORD)stream->with.rate,
        .nAvgBytesPerSec = (DWORD)stream->with.rate * block,
        .nBlockAlign = block,
        .wBitsPerSample = 16,
    };
    if (SUCCEEDED(result)) {
        const DWORD flags = AUDCLNT_STREAMFLAGS_EVENTCALLBACK | AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM |
                            AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY;
        const REFERENCE_TIME length = 400000; /* 40 ms */
        result = IAudioClient_Initialize(stream->client, AUDCLNT_SHAREMODE_SHARED, flags, length, 0, &format, NULL);
    }
    if (SUCCEEDED(result)) {
        result = IAudioClient_GetBufferSize(stream->client, &stream->buffer);
    }
    if (SUCCEEDED(result)) {
        result = IAudioClient_SetEventHandle(stream->client, stream->wanted);
    }
    if (SUCCEEDED(result)) {
        result = IAudioClient_GetService(stream->client, &IID_IAudioRenderClient, (void **)&stream->render);
    }
    return result;
}

static void close_device(AAudioStream *stream)
{
    if (stream->render) {
        IAudioRenderClient_Release(stream->render);
    }
    if (stream->client) {
        IAudioClient_Release(stream->client);
    }
    if (stream->wanted) {
        CloseHandle(stream->wanted);
    }
}

static void *sound_thread(void *argument)
{
    AAudioStream *stream = argument;
    CoInitializeEx(NULL, COINIT_MULTITHREADED);
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL);
    if (FAILED(play(stream)) && !__atomic_load_n(&stream->ending, __ATOMIC_ACQUIRE)) {
        stream->with.error(stream, stream->with.error_user, AAUDIO_ERROR_DISCONNECTED);
    }
    CoUninitialize();
    return NULL;
}

static bool open_output(AAudioStream *stream)
{
    CoInitializeEx(NULL, COINIT_MULTITHREADED); /* the caller's thread keeps it */
    stream->wanted = CreateEventW(NULL, FALSE, FALSE, NULL);
    return stream->wanted && SUCCEEDED(open_device(stream));
}

static bool set_running(AAudioStream *stream, bool on)
{
    __atomic_store_n(&stream->running, on, __ATOMIC_RELEASE);
    const HRESULT result = on ? IAudioClient_Start(stream->client) : IAudioClient_Stop(stream->client);
    return SUCCEEDED(result) || result == AUDCLNT_E_NOT_STOPPED;
}

#else

static void *sound_thread(void *argument)
{
    AAudioStream *stream = argument;
    struct timespec next;
    clock_gettime(CLOCK_MONOTONIC, &next);
    while (!__atomic_load_n(&stream->ending, __ATOMIC_ACQUIRE)) {
        next.tv_nsec += (long)(stream->with.frames * 1000000000LL / stream->with.rate);
        while (next.tv_nsec >= 1000000000L) {
            next.tv_nsec -= 1000000000L;
            next.tv_sec++;
        }
        clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &next, NULL);
        if (__atomic_load_n(&stream->running, __ATOMIC_ACQUIRE)) {
            stream->with.data(stream, stream->with.data_user, stream->piece, stream->with.frames);
        }
    }
    return NULL;
}

static bool open_output(AAudioStream *stream)
{
    (void)stream;
    return true;
}

static void close_device(AAudioStream *stream)
{
    (void)stream;
}

static bool set_running(AAudioStream *stream, bool on)
{
    __atomic_store_n(&stream->running, on, __ATOMIC_RELEASE);
    return true;
}

#endif

aaudio_result_t AAudioStreamBuilder_openStream(AAudioStreamBuilder *builder, AAudioStream **out)
{
    AAudioStream *stream = calloc(1, sizeof(*stream));
    int16_t *piece = calloc((size_t)builder->frames * (size_t)builder->channels, sizeof(*piece));
    if (!stream || !piece) {
        free(stream);
        free(piece);
        return AAUDIO_ERROR_NO_MEMORY;
    }
    stream->with = *builder;
    stream->piece = piece;
    if (!open_output(stream)) {
        AAudioStream_close(stream);
        return AAUDIO_ERROR_UNAVAILABLE;
    }
    *out = stream;
    return AAUDIO_OK;
}

aaudio_result_t AAudioStream_requestStart(AAudioStream *stream)
{
    if (!stream->started) {
        stream->started = !pthread_create(&stream->thread, NULL, sound_thread, stream);
    }
    return stream->started && set_running(stream, true) ? AAUDIO_OK : AAUDIO_ERROR_DISCONNECTED;
}

aaudio_result_t AAudioStream_requestPause(AAudioStream *stream)
{
    return set_running(stream, false) ? AAUDIO_OK : AAUDIO_ERROR_DISCONNECTED;
}

aaudio_result_t AAudioStream_requestStop(AAudioStream *stream)
{
    return AAudioStream_requestPause(stream);
}

/* Not from a callback. */
aaudio_result_t AAudioStream_close(AAudioStream *stream)
{
    __atomic_store_n(&stream->ending, true, __ATOMIC_RELEASE);
    if (stream->started) {
        pthread_join(stream->thread, NULL);
    }
    close_device(stream);
    free(stream->piece);
    free(stream);
    return AAUDIO_OK;
}
