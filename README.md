## Overview

Anomaly Inspection Desktop App is an industrial machine vision application for visual inspection using anomaly detection.

The application is developed using **Python 3.14.12** with **PySide6** for the desktop interface, **Anomalib** for anomaly detection, **OpenCV** for image processing, and **SQLite** for inspection records.

The system integrates image acquisition, reference-based part presence verification, inspection zone configuration, anomaly inference, result classification, and inspection history.

Anomaly inference supports both CPU and GPU execution. Application modules are compiled using Cython and packaged using PyInstaller for desktop distribution.

## Application Preview

![Application Preview](assets/screenshots/sample.png)

## Core Functionality

- Image and camera-based inspection.
- Webcam and GigE Vision camera acquisition.
- Reference image capture and inspection zone configuration.
- Part presence verification before anomaly inference.
- Configurable anomaly detection models and thresholds.
- CPU and GPU inference.
- Inspection result classification: OK, NG, NO_PART, and ERROR.
- Inspection image visualization and processing metrics.
- Local inspection records and history management.
- Compiled desktop application distribution.

## Documentation

- [System Architecture](docs/architecture.md)