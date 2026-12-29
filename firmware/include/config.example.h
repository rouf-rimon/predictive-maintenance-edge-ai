/* PdM edge node configuration — copy to config.h, fill in site values.
 * CONCEPT FIRMWARE: written against STM32 HAL + CMSIS-DSP APIs as a
 * hardware-ready design. Not yet compiled/flashed on a physical board;
 * bring-up steps are in docs/test-plan.md. */
#ifndef PDM_CONFIG_H
#define PDM_CONFIG_H

#define PDM_DEVICE_ID        "motor-01"
#define PDM_FS_HZ            5120      /* vibration + current sample rate */
#define PDM_WINDOW_SAMPLES   4096      /* 0.8 s window, df = 1.25 Hz      */
#define PDM_MEASURE_PERIOD_S 60        /* duty cycle: 0.8 s per minute    */
#define PDM_RPM_NOMINAL      1480.0f   /* or tachometer/VFD feedback      */

/* Bearing geometry (SKF 6205) — defect freqs computed at runtime */
#define PDM_BEARING_BALLS    9
#define PDM_BALL_D_MM        7.938f
#define PDM_PITCH_D_MM       38.5f

/* MQTT (TLS, QoS1 retained alarm / QoS0 telemetry, LWT on status) */
#define PDM_MQTT_BROKER      "mqtt.example.local"
#define PDM_MQTT_PORT        8883
#define PDM_TOPIC_TELEMETRY  "pdm/" PDM_DEVICE_ID "/telemetry"
#define PDM_TOPIC_ALARM      "pdm/" PDM_DEVICE_ID "/alarm"
#define PDM_TOPIC_STATUS     "pdm/" PDM_DEVICE_ID "/status"

/* Alarm thresholds — mirror pdm_edge/health.py exactly */
#define PDM_VEL_WATCH_MM_S   2.8f      /* ISO 20816 zone B/C              */
#define PDM_VEL_TRIP_MM_S    7.1f      /* hard trip                       */
#define PDM_DEFECT_SNR_WATCH 5.0f
#define PDM_DEFECT_SNR_ALARM 8.0f
#define PDM_PERSIST_UP       3         /* consecutive windows to escalate */
#define PDM_PERSIST_DOWN     5

#endif
