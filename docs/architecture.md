# System Architecture

## Inspection Pipeline

```mermaid
flowchart TB
    subgraph INPUT["INPUT"]
        direction LR
        Image["Image File"]
        Camera["Camera"]
    end

    subgraph PROCESSING["PROCESSING"]
        direction TB
        Acquisition["Image Acquisition"]
        Presence["Part Presence Verification"]
        Decision{"Part Present?"}
        Inference["Anomaly Inference<br/>CPU or GPU"]
        Classification["Result Classification"]
        NoPart["NO_PART"]

        Acquisition --> Presence
        Presence --> Decision
        Decision -->|Yes| Inference
        Decision -->|No| NoPart
        Inference --> Classification
    end

    subgraph OUTPUT["OUTPUT"]
        direction TB
        Result["Inspection Result"]
        Visualization["Image Visualization"]
        Database[("SQLite")]
        Storage["Image Storage"]

        Result --> Visualization
        Result --> Database
        Result --> Storage
    end

    Image --> Acquisition
    Camera --> Acquisition
    Classification --> Result
    NoPart --> Result
```

The inspection pipeline verifies part presence using a reference image and configured inspection zones before executing anomaly inference.

When a part is present, the configured anomaly detection model evaluates the inspection image. The pipeline produces an inspection result, visualization images, and processing metrics.

## Core Components

| Component | Responsibility |
| --- | --- |
| Image Acquisition | Acquire images from files or cameras. |
| Part Presence Verification | Evaluate part presence using the reference image and inspection zones. |
| Anomaly Inference | Execute the configured anomaly detection model on CPU or GPU. |
| Result Classification | Determine the inspection result from the pipeline output. |
| Database | Store inspection records using SQLite. |
| Image Storage | Store inspection images as files. |
| User Interface | Provide configuration, inspection, visualization, and history workflows. |

## Inspection Results

| Result | Description |
| --- | --- |
| OK | The inspected part satisfies the anomaly decision criteria. |
| NG | The inspected part fails the anomaly decision criteria. |
| NO_PART | Part presence verification fails. |
| ERROR | An error occurs during inspection. |

## User Interface Architecture

```mermaid
flowchart TB
    Main["Main Window"]
    Toolbar["Workflow Toolbar"]

    subgraph PAGES["WORKFLOW PAGES"]
        direction LR
        Setup["Project Setup"]
        Reference["Capture Reference"]
        Zones["Draw Zones"]
        Image["Inspect Image"]
        Camera["Inspect Camera"]
        History["Inspection History"]
    end

    Active["Active Workflow"]

    subgraph WORKSPACE["DOCK WORKSPACE"]
        direction LR
        Controls["Controls"]
        Visualization["Visualization"]
        Details["Details"]
    end

    Main --> Toolbar

    Toolbar --> Setup
    Toolbar --> Reference
    Toolbar --> Zones
    Toolbar --> Image
    Toolbar --> Camera
    Toolbar --> History

    Setup --> Active
    Reference --> Active
    Zones --> Active
    Image --> Active
    Camera --> Active
    History --> Active

    Active --> Controls
    Active --> Visualization
    Active --> Details
```

The desktop interface uses PySide6 with three dock widgets. Each workflow provides its own controls, visualization, and details panels.

The main window manages workflow navigation and dock layout. Each dock uses a stacked widget to display the panel associated with the selected workflow.

| Component | Responsibility |
| --- | --- |
| Main Window | Manage application navigation and dock layout. |
| Workflow Toolbar | Provide application menus and workflow selection. |
| Controls Dock | Display workflow-specific configuration and controls. |
| Visualization Dock | Display images, inspection regions, and inspection records. |
| Details Dock | Display status, inspection results, and processing metrics. |
| Workflow Pages | Define the interface and behavior of each workflow. |
| Components | Provide shared UI components. |
| Style Sheet | Define application-wide visual styling. |

## Build and Distribution Architecture

```mermaid
flowchart TB
    subgraph SOURCE["APPLICATION SOURCE"]
        direction LR
        Python["Python Modules"]
        UI["PySide6 Interface"]
        Assets["Application Assets"]
        Dependencies["Runtime Dependencies"]
    end

    subgraph BUILD["BUILD PROCESS"]
        direction TB
        Cython["Cython Compilation"]
        Compiler["Native Compilation"]
        Modules["Compiled Extension Modules"]
        PyInstaller["PyInstaller Packaging"]

        Cython --> Compiler
        Compiler --> Modules
        Modules --> PyInstaller
    end

    subgraph DISTRIBUTION["DISTRIBUTION"]
        direction LR
        Executable["Application Executable"]
        Runtime["Bundled Runtime and Resources"]
    end

    Python --> Cython
    UI --> PyInstaller
    Assets --> PyInstaller
    Dependencies --> PyInstaller

    PyInstaller --> Executable
    PyInstaller --> Runtime
```

Application modules are compiled into native extension modules using Cython and a C/C++ compiler.

PyInstaller packages the application, compiled modules, PySide6 runtime, dependencies, and required resources into a distributable Windows desktop application.

| Component | Responsibility |
| --- | --- |
| Cython | Translate application modules into compilable native source code. |
| C/C++ Compiler | Compile native source code into Python extension modules. |
| PySide6 | Provide the Qt desktop interface and runtime. |
| PyInstaller | Package the application and required runtime dependencies. |

## Technology Stack

| Technology | Purpose |
| --- | --- |
| Python 3.14.12 | Application development |
| PySide6 | Desktop graphical interface |
| Anomalib | Anomaly detection |
| PyTorch | Model inference |
| OpenCV | Image acquisition and processing |
| SQLite | Inspection records |
| YAML | Inspection configuration |
| JSON | Inspection zone configuration |
| Cython | Application module compilation |
| PyInstaller | Desktop application packaging |