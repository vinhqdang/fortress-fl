# Energy calibration figures (derived from published sources)

## Radios (J/bit = P / R, with P = I x V)
| Radio | Low | Typical | High | Source and arithmetic |
|---|---|---|---|---|
| BLE, radio TX only (CC2540) | 66 nJ | 84 nJ | - | Siekkinen 2012 Table II: Ptx=84 mW, 8 us/byte (=1 Mb/s): 84 mW x 1 us. RX 66 mW -> 66 nJ/bit |
| BLE, whole connection event (CC2540) | ~0.19 uJ | ~0.32 uJ | - | Same Table II, slave, 3 V: 1 frame of 27 B: 15 uJ wakeup + 18 uJ TX + 33.6 uJ MCU + small ~ 70 uJ / 216 bit; 4 frames: ~168 uJ / 864 bit. Excludes headers, RX of acks (approximate, my derivation) |
| BLE, ESP32 chip level | - | 0.43 uJ | - | Table 5-4: TX 130 mA x 3.3 V = 0.429 W / 1 Mb/s; RX 95-100 mA -> 0.32 uJ/bit |
| 802.15.4 (CC2530) | - | ~0.3-0.9 uJ | - | Siekkinen Table III: TX 90 mW, 32 us/B (250 kb/s) -> 0.36 uJ/bit radio only; paper says BLE ~2.5x better per event |
| Wi-Fi ESP32 802.11n MCS7 | 8 nJ | ~30 nJ | 790 nJ | Table 5-4: 180 mA x 3.3 V = 0.594 W. At PHY 72.2 Mb/s (peak, my assumption): 8.2 nJ/bit. At 20 Mb/s assumed realistic throughput: 30 nJ/bit (throughput assumption is mine, not from the datasheet). 802.11b 1 Mb/s, 240 mA: 0.792 W / 1 Mb/s = 792 nJ/bit. 54 Mb/s g (190 mA): 11.6 nJ/bit. RX 97.5 mA, 65 Mb/s: 5.0 nJ/bit |
| LoRa SX1276 | 1.8 uJ | 52 uJ | 1.35 mJ | Datasheet Rev 7 Table 6 and LoRa table, VDD 3.3 V. Low: 20 mA (+7 dBm) -> 66 mW / 37.5 kb/s (SF6, BW500) = 1.76 uJ. Typical: 87 mA (+17 dBm PA_BOOST) -> 0.287 W / 5.47 kb/s (SF7, BW125, CR4/5) = 52 uJ. +20 dBm 120 mA: 0.396 W / 5.47 kb/s = 72 uJ. High: 0.396 W / 293 b/s (SF12) = 1.35 mJ. Data rates from the standard LoRa formula Rb = SF x BW / 2^SF x CR (my computation); datasheet lists max 37.5 kb/s, min 0.018 kb/s. RX: 10.3 mA (BW125) |
| NB-IoT (Quectel-class N211 / R410M modems) | 3.0 uJ | 5.7 uJ | 71 uJ | Sorensen 2022 Table X, Ptx = 742.9 mW (N211), 1421.4 mW (R410M) at 23 dBm; Table II peak UL: 250 kb/s multi-tone, 20 kb/s single-tone. 0.743/250k = 3.0 uJ; 1.421/250k = 5.7 uJ; 1.421/20k = 71 uJ; 0.743/20k = 37 uJ. Rates are peak, so real values are higher. Sync energy 160-362 mJ (NB-IoT) per attach |

## Compute (Baller, Jindal, Chadha, Gerndt, DeepEdgeBench)
Benchmarked model: MobileNetV2 "float v2 1.4 224" (plus Lite, quantised variants and MobileNetV1 0.25 quant), 5000 images per run, whole-board wall power, so idle baseline is included. Model cost used: 582 M MACs = 1.164 GFLOP/inference (TF-Slim table, seen via mirrors only; assumes the benchmarked "Lite" model is the same net).
| Device / config | Source numbers | Arithmetic | nJ/FLOP |
|---|---|---|---|
| Raspberry Pi 4 CPU, MobileNetV2 Lite | 61.9 Wm, 965.1 s per 5000 images (Sec. V, Fig. 5) | 61.9 x 60 J = 3714 J / 5000 = 0.743 J/inf (avg 3.85 W); /1.164e9 | 0.64 |
| Raspberry Pi 4 CPU, MobileNetV2 | 82.7 Wm | 4962 J/5000 = 0.992 J; /1.164e9 | 0.85 |
| Jetson Nano CPU, MobileNetV2 Lite | 52.3 Wm, 905.1 s | 0.628 J/inf | 0.54 |
| Jetson Nano TensorRT, MobileNetV2 | 13.64 Wm | 818 J/5000 = 0.164 J | 0.14 |
Range for the cost model: about 0.1 to 1 nJ/FLOP (low 0.14 accelerated, typical 0.6 CPU, high 0.85). Coral Dev Board 1.543 Wm quoted "across all MobileNetV2 models", ambiguous, not used. Quantised int8 runs are not FLOP-comparable.

## Could not verify or caveats
- Soler-Fernandez 2026 exists (Sensors 26(1):301, 2 Jan 2026, five authors) but is a SX1276 power-state model, no explicit J/bit; I only found 13.2 mA RX, ~35 mJ per 1800 B event at 0 dBm (=~2.4 uJ/bit if the whole event is attributed to 14400 data bits; my arithmetic, includes startup/RX). Use the Semtech datasheet for per-bit instead.
- arXiv:1809.04142 is Piyare, Murphy, Magno, Benini (WiMob 2018), a TDMA/wake-up receiver paper, not primarily SX1276 energy measurements. It reports <46 mJ active, 1.83 uW idle. Magno is third author. WiMob DOI/pages come from a secondary record only.
- Sorensen et al. arXiv:2106.13286 is the JIoT 2022 paper (vol 9 no 12 pp 9804-9819); Table X holds the power values, but there is no J/bit figure in the paper; rates are peak rates from Table II.
- DeepEdgeBench: first author is Baller, not Jindal; IC2E DOI/pages (20-30) from a TUM record, not IEEE Xplore. 582 MMAC figure not read from the primary TF-Slim README. Fig. 5 values read from text, not the figure.
- ESP32 datasheet v5.3 (copyright 2026; release date not located in the revision table). Wi-Fi throughput of 20 Mb/s is my assumption.
- Siekkinen Fig. 3 energy-utility values were not read numerically; the whole-event BLE figures are my derivation from Table II (header lengths not included).
