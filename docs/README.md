---
title: RoomPulse
colorFrom: indigo
colorTo: yellow
sdk: static
app_file: index.html
short_description: WiFi CSI care-room monitor with an abstaining layer
pinned: false
---

# RoomPulse

A care-room activity monitor built on WiFi channel state information: one ESP32-S3 link, no camera,
no wearable. Four postures (lying, sitting, standing, walking) from a logistic regression trained on the
public ESP32-S3 CSI dataset, plus a decision layer that is allowed to abstain.

Every number on the page is computed in the browser from the grouped 5-fold out-of-fold probabilities of
the saved run. Nothing is trained at load time and nothing is typed by hand.

- Monitor: replay a recording window by window, with the decision layer live.
- Metrics: confusion matrix, per-class scores, and the N / tau sweep with its cost model.
- Your capture: load an ESP32-S3 CSI csv and see the same pipeline applied to it (illustrative only).

Dataset: Bl4ckd09, *ESP32-S3 WiFi CSI Human Activity Dataset (2025)*, CC-BY-4.0,
https://huggingface.co/datasets/imPiglet/esp32s3-csi-har-2025
