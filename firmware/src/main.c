/* Predictive Maintenance edge node — firmware concept (STM32H7).
 *
 * STATUS: hardware-ready design, NOT yet compiled or run on a board.
 * The signal chain mirrors the tested Python reference (pdm_edge/)
 * function-for-function so simulation results transfer:
 *   DMA sampling -> Hann FFT (CMSIS-DSP) -> envelope analysis ->
 *   30 features -> random-forest traversal (exported node arrays) ->
 *   alarm state machine -> MQTT JSON (<512 B, features only, no raw
 *   waveform streaming — that is the point of edge inference).
 *
 * Sampling: timer-triggered ADC, 3 channels scanned (radial accel,
 * axial accel, CT clamp) at 5120 Hz into a double buffer via DMA.
 * Temperature (PT100/MAX31865 over SPI) read once per window.
 * Between windows the MCU sleeps; average power budget in
 * docs/firmware-spec.md.
 */
#include <stdint.h>
#include <string.h>
#include <math.h>
#include "config.h"
/* #include "stm32h7xx_hal.h"  -- board support, bring-up phase */
/* #include "arm_math.h"       -- CMSIS-DSP FFT                 */
/* #include "model_export.h"   -- generated from data/model_export.json */

#define N PDM_WINDOW_SAMPLES
static int16_t  dma_buf[2][N * 3];        /* x, z, current interleaved */
static float    fft_buf[N * 2];           /* complex working buffer    */
static float    features[30];

/* --- acquisition ---------------------------------------------------- */
/* Timer TIM2 TRGO at PDM_FS_HZ triggers ADC1 injected scan; DMA writes
 * dma_buf[active]. On half/full-complete callback the finished buffer is
 * handed to process_window() and the other buffer fills. Anti-alias:
 * 2-pole RC at 2 kHz per accel channel + CT burden RC (see spec). */

/* --- feature extraction (mirrors pdm_edge/features.py) -------------- */
static float peak_near(const float *amp, float df, float target_hz);
static void  envelope_spectrum(const float *x, float *env_amp);
static void  extract_features(const int16_t *raw, float temp_c,
                              float rpm, float *out30);

/* --- inference: traverse exported trees ------------------------------ */
/* Node struct (float-threshold build, 12 B/node; int8-quantised build
 * 7 B/node — both exported by the Python trainer, accuracy delta
 * measured in data/metrics.json: none on synthetic test set).        */
typedef struct { int16_t feature; float threshold;
                 int16_t left, right; int8_t label; } pdm_node_t;
/* extern const pdm_node_t pdm_trees[]; extern const uint16_t tree_offsets[]; */

static int forest_predict(const float *f, float *fault_prob)
{
    /* for each tree: walk nodes while feature >= 0, vote at leaf;
     * fault_prob = 1 - healthy vote share. 40 trees x depth 8 =
     * <=320 comparisons, negligible next to the FFTs. */
    (void)f; *fault_prob = 0.0f; return 0; /* placeholder, bring-up */
}

/* --- alarm state machine (mirrors pdm_edge/health.py) ---------------- */
typedef enum { NORMAL, WATCH, ALARM, CRITICAL } alarm_state_t;
static alarm_state_t alarm_update(float fault_prob, float vel_mm_s,
                                  float defect_snr, float health_index);

/* --- MQTT publish ----------------------------------------------------- */
/* Telemetry every window (QoS0); alarm on state change (QoS1, retained);
 * LWT "offline" on pdm/<id>/status. Payload schema = mqtt_payload()
 * in pdm_edge/health.py, validated by tests/test_pdm.py.              */
static void publish_telemetry(alarm_state_t st, int fault, float prob,
                              float hi, float vel, float temp_c);

int main(void)
{
    /* HAL_Init(); clocks; ADC+DMA; SPI temp; Ethernet/WiFi; MQTT TLS. */
    for (;;) {
        /* wait for DMA window -> extract -> predict -> alarm -> publish
         * -> sleep until next PDM_MEASURE_PERIOD_S tick (RTC wakeup).
         * Watchdog kicked only after a full successful cycle.        */
    }
}
