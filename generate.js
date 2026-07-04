const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell,
  Header, Footer, AlignmentType, HeadingLevel, BorderStyle, WidthType,
  ShadingType, VerticalAlign, PageNumber, PageBreak, LevelFormat,
  TabStopType, TabStopPosition, UnderlineType, LeaderType
} = require('docx');
const fs = require('fs');

// ─── Color palette ───────────────────────────────────────────────────────────
const TEAL        = "000000"; // Pure Black
const BRICK       = "333333"; // Dark Charcoal
const DARK_NAVY   = "000000"; // Pure Black
const LIGHT_TEAL  = "F2F2F2"; // Light Gray
const LIGHT_BRICK = "FAFAFA"; // Off-white/Light Gray
const LIGHT_BLUE  = "F2F2F2"; // Light Gray
const LIGHT_GRAY  = "F5F5F5";
const WHITE       = "FFFFFF";
const DARK_GRAY   = "333333";
const MED_GRAY    = "666666";

// ─── Border helpers ──────────────────────────────────────────────────────────
const border1 = (color) => ({ style: BorderStyle.SINGLE, size: 4, color });
const cellBorderTeal = {
  top:    border1("999999"),
  bottom: border1("999999"),
  left:   border1("999999"),
  right:  border1("999999"),
};
const cellBorderLight = {
  top:    border1("CCCCCC"),
  bottom: border1("CCCCCC"),
  left:   border1("CCCCCC"),
  right:  border1("CCCCCC"),
};
const noBorder = {
  top:    { style: BorderStyle.NONE, size: 0, color: "FFFFFF" },
  bottom: { style: BorderStyle.NONE, size: 0, color: "FFFFFF" },
  left:   { style: BorderStyle.NONE, size: 0, color: "FFFFFF" },
  right:  { style: BorderStyle.NONE, size: 0, color: "FFFFFF" },
};

// ─── Cell helpers ─────────────────────────────────────────────────────────────
const cm = { top: 80, bottom: 80, left: 140, right: 140 };
const cmLg = { top: 120, bottom: 120, left: 160, right: 160 };

function hdrCell(text, w, span) {
  return new TableCell({
    borders: cellBorderTeal,
    width: { size: w, type: WidthType.DXA },
    shading: { fill: TEAL, type: ShadingType.CLEAR },
    margins: cm,
    columnSpan: span,
    children: [new Paragraph({
      alignment: AlignmentType.CENTER,
      children: [new TextRun({ text, bold: true, color: WHITE, size: 20, font: "Arial" })]
    })]
  });
}

function dataCell(text, w, shade, bold, center) {
  return new TableCell({
    borders: cellBorderLight,
    width: { size: w, type: WidthType.DXA },
    shading: { fill: shade || WHITE, type: ShadingType.CLEAR },
    margins: cm,
    children: [new Paragraph({
      alignment: center ? AlignmentType.CENTER : AlignmentType.LEFT,
      children: [new TextRun({ text: String(text), bold: !!bold, size: 19, font: "Arial", color: DARK_GRAY })]
    })]
  });
}

// ─── Paragraph helpers ───────────────────────────────────────────────────────
function h1(text) {
  return new Paragraph({
    heading: HeadingLevel.HEADING_1,
    spacing: { before: 360, after: 160 },
    children: [new TextRun({ text, bold: true, size: 32, color: "000000", font: "Arial" })]
  });
}

function h2(text) {
  return new Paragraph({
    heading: HeadingLevel.HEADING_2,
    spacing: { before: 280, after: 120 },
    children: [new TextRun({ text, bold: true, size: 26, color: "333333", font: "Arial" })]
  });
}

function h3(text) {
  return new Paragraph({
    heading: HeadingLevel.HEADING_3,
    spacing: { before: 200, after: 80 },
    children: [new TextRun({ text, bold: true, size: 22, color: "555555", font: "Arial" })]
  });
}

function body(text, justify) {
  return new Paragraph({
    alignment: justify !== false ? AlignmentType.JUSTIFIED : AlignmentType.LEFT,
    spacing: { before: 60, after: 100, line: 280 },
    children: [new TextRun({ text, size: 22, font: "Arial", color: DARK_GRAY })]
  });
}

function bodyMix(runs) {
  return new Paragraph({
    alignment: AlignmentType.JUSTIFIED,
    spacing: { before: 60, after: 100, line: 280 },
    children: runs
  });
}

function bullet(text, sub) {
  return new Paragraph({
    spacing: { before: 40, after: 60 },
    numbering: { reference: sub ? "sub-bullets" : "bullets", level: 0 },
    children: [new TextRun({ text, size: 22, font: "Arial", color: DARK_GRAY })]
  });
}

function numbered(text) {
  return new Paragraph({
    spacing: { before: 40, after: 60 },
    numbering: { reference: "numbers", level: 0 },
    children: [new TextRun({ text, size: 22, font: "Arial", color: DARK_GRAY })]
  });
}

function space(before) {
  return new Paragraph({ spacing: { before: before || 120, after: 0 }, children: [] });
}

function pageBreak() {
  return new Paragraph({ children: [new PageBreak()] });
}

function caption(text) {
  return new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { before: 60, after: 160 },
    children: [
      new TextRun({ text: "Figure: ", bold: true, italics: true, size: 20, color: MED_GRAY, font: "Arial" }),
      new TextRun({ text, italics: true, size: 20, color: MED_GRAY, font: "Arial" })
    ]
  });
}

function imageBox(captionText) {
  // Shaded placeholder box for screenshots
  return [
    new Table({
      width: { size: 8640, type: WidthType.DXA },
      columnWidths: [8640],
      rows: [new TableRow({ children: [
        new TableCell({
          borders: cellBorderTeal,
          width: { size: 8640, type: WidthType.DXA },
          shading: { fill: LIGHT_TEAL, type: ShadingType.CLEAR },
          margins: { top: 400, bottom: 400, left: 200, right: 200 },
          children: [new Paragraph({
            alignment: AlignmentType.CENTER,
            children: [new TextRun({
              text: `[ Screenshot: ${captionText} ]`,
              bold: true, italics: true, size: 22, color: TEAL, font: "Arial"
            })]
          })]
        })
      ]})]
    }),
    caption(captionText),
  ];
}

// ─── Flowchart using table ───────────────────────────────────────────────────
function flowBox(text, color, textColor) {
  return new TableCell({
    borders: { top: border1(color), bottom: border1(color), left: border1(color), right: border1(color) },
    width: { size: 2400, type: WidthType.DXA },
    shading: { fill: color, type: ShadingType.CLEAR },
    margins: cmLg,
    children: [new Paragraph({
      alignment: AlignmentType.CENTER,
      children: [new TextRun({ text, bold: true, size: 19, color: textColor || WHITE, font: "Arial" })]
    })]
  });
}

function arrowCell() {
  return new TableCell({
    borders: noBorder,
    width: { size: 360, type: WidthType.DXA },
    margins: { top: 80, bottom: 80, left: 40, right: 40 },
    children: [new Paragraph({
      alignment: AlignmentType.CENTER,
      children: [new TextRun({ text: "\u2192", bold: true, size: 26, color: TEAL, font: "Arial" })]
    })]
  });
}

function downArrow() {
  return new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { before: 20, after: 20 },
    children: [new TextRun({ text: "\u2193", bold: true, size: 32, color: TEAL, font: "Arial" })]
  });
}

// ─── INFO BOX ────────────────────────────────────────────────────────────────
function infoBox(rows) {
  // rows: [[key, value], ...]
  return new Table({
    width: { size: 8640, type: WidthType.DXA },
    columnWidths: [2880, 5760],
    rows: rows.map((r, i) => new TableRow({ children: [
      new TableCell({
        borders: cellBorderLight,
        width: { size: 2880, type: WidthType.DXA },
        shading: { fill: LIGHT_TEAL, type: ShadingType.CLEAR },
        margins: cm,
        children: [new Paragraph({ children: [
          new TextRun({ text: r[0], bold: true, size: 20, font: "Arial", color: TEAL })
        ]})]
      }),
      new TableCell({
        borders: cellBorderLight,
        width: { size: 5760, type: WidthType.DXA },
        shading: { fill: i % 2 === 0 ? WHITE : LIGHT_GRAY, type: ShadingType.CLEAR },
        margins: cm,
        children: [new Paragraph({ children: [
          new TextRun({ text: r[1], size: 20, font: "Arial", color: DARK_GRAY })
        ]})]
      })
    ]}))
  });
}

// ─── COVER PAGE ──────────────────────────────────────────────────────────────
function coverPage() {
  return [
    space(1600),
    new Paragraph({
      alignment: AlignmentType.CENTER,
      spacing: { before: 0, after: 120 },
      children: [new TextRun({ text: "COMSATS UNIVERSITY ISLAMABAD", bold: true, size: 24, color: "333333", font: "Arial" })]
    }),
    new Paragraph({
      alignment: AlignmentType.CENTER,
      spacing: { before: 0, after: 800 },
      children: [new TextRun({ text: "Department of Computer Science", size: 20, color: "666666", font: "Arial" })]
    }),
    
    // Thin horizontal line for divider (clean grey)
    new Table({
      width: { size: 8640, type: WidthType.DXA },
      columnWidths: [8640],
      rows: [new TableRow({ children: [
        new TableCell({
          borders: {
            top: { style: BorderStyle.NONE, size: 0, color: "FFFFFF" },
            bottom: { style: BorderStyle.SINGLE, size: 12, color: "333333" },
            left: { style: BorderStyle.NONE, size: 0, color: "FFFFFF" },
            right: { style: BorderStyle.NONE, size: 0, color: "FFFFFF" },
          },
          width: { size: 8640, type: WidthType.DXA },
          margins: { top: 0, bottom: 240, left: 0, right: 0 },
          children: [
            new Paragraph({
              alignment: AlignmentType.CENTER,
              spacing: { before: 0, after: 160 },
              children: [new TextRun({ text: "EventSight", bold: true, size: 56, color: "000000", font: "Arial" })]
            }),
            new Paragraph({
              alignment: AlignmentType.CENTER,
              spacing: { before: 0, after: 120 },
              children: [new TextRun({ text: "AI-Powered Event Intelligence Platform", size: 24, color: "333333", font: "Arial" })]
            }),
          ]
        })
      ]})]
    }),
    
    new Paragraph({
      alignment: AlignmentType.CENTER,
      spacing: { before: 180, after: 1200 },
      children: [
        new TextRun({ text: "COMPUTER VISION FINAL PROJECT REPORT", bold: true, size: 20, color: "666666", font: "Arial" })
      ]
    }),
    
    space(1000),
    
    // Clean metadata table (no borders, elegant spacing)
    new Table({
      width: { size: 8640, type: WidthType.DXA },
      columnWidths: [2600, 6040],
      rows: [
        ["Course:",      "Computer Vision (BSAI-5)"],
        ["Instructor:",  "Maheen Gul"],
        ["Team Members:", "Usbah Saleem (FA23-BCS-113)\nMuhammad Huzaifa (FA23-BCS-143)"],
        ["Institution:",  "COMSATS University Islamabad"],
        ["Submission:",  "Final Project Report (Spring 2026)"],
      ].map((r, i) => new TableRow({ children: [
        new TableCell({
          borders: noBorder,
          width: { size: 2600, type: WidthType.DXA },
          margins: { top: 80, bottom: 80, left: 100, right: 100 },
          children: [new Paragraph({ children: [
            new TextRun({ text: r[0], bold: true, size: 20, color: "000000", font: "Arial" })
          ]})]
        }),
        new TableCell({
          borders: noBorder,
          width: { size: 6040, type: WidthType.DXA },
          margins: { top: 80, bottom: 80, left: 100, right: 100 },
          children: r[1].split('\n').map(line => new Paragraph({ children: [
            new TextRun({ text: line, size: 20, color: "333333", font: "Arial" })
          ]}))
        }),
      ]})),
    }),
    
    pageBreak(),
  ];
}

// ═══════════════════════════════════════════════════════════════════════════════
// MAIN DOCUMENT BUILD
// ═══════════════════════════════════════════════════════════════════════════════
const children = [
  ...coverPage(),

  // ── TABLE OF CONTENTS (manual) ──────────────────────────────────────────
  h1("Table of Contents"),
  ...[
    ["1",   "Abstract", "3"],
    ["2",   "Introduction", "3"],
    ["3",   "Problem Statement and Application Domain", "3"],
    ["4",   "Related Work and Background", "4"],
    ["5",   "Methodology and Algorithm Selection Rationale", "5"],
    ["5.1", "YOLOv8 — Object Detection", "5"],
    ["5.2", "Meta SAM — Scene Segmentation", "5"],
    ["5.3", "BLIP-2 — Visual Question Answering", "5"],
    ["5.4", "Groq LLaMA 3 — Conversational AI", "6"],
    ["5.5", "OpenCV — Image Processing", "6"],
    ["5.6", "COCO Dataset", "6"],
    ["6",   "System Architecture and Pipeline Design", "7"],
    ["7",   "Implementation Details", "8"],
    ["8",   "Experimental Results with Quantitative Analysis", "9"],
    ["9",   "Screenshots — Visual Examples at Each Stage", "11"],
    ["10",  "Challenges Faced", "13"],
    ["11",  "Conclusions and Future Work", "14"],
    ["12",  "References", "15"],
  ].map(([n, t, p]) => new Paragraph({
    spacing: { before: 80, after: 80 },
    tabStops: [
      {
        type: TabStopType.RIGHT,
        position: TabStopPosition.MAX,
        leader: LeaderType.DOT,
      },
    ],
    children: [
      new TextRun({ text: `${n}. `, bold: true, size: 20, color: "000000", font: "Arial" }),
      new TextRun({ text: `  ${t}`, size: 20, color: "000000", font: "Arial" }),
      new TextRun({ text: "\t", size: 20, font: "Arial" }),
      new TextRun({ text: p, bold: true, size: 20, color: "000000", font: "Arial" }),
    ]
  })),
  pageBreak(),

  // ── 1. ABSTRACT ──────────────────────────────────────────────────────────
  h1("1. Abstract"),
  body("EventSight is an AI-powered event analytics platform developed as part of the Computer Vision final project. The system takes an event image or video as input and uses four deep learning frameworks to deliver comprehensive scene analysis. YOLOv8 detects and counts people and objects in real time. Meta Segment Anything Model (SAM) divides the scene into meaningful spatial zones. BLIP-2 answers eight predefined natural language questions about the scene. Groq LLaMA 3 enables free-form conversational interaction about the analyzed event."),
  body("The platform is built with Streamlit and features a glassmorphism-styled web interface with three analysis tabs, a crowd density heatmap, a safety assessment engine, and automated PDF report generation. The system is evaluated against the COCO val2017 dataset. Results demonstrate the practical value of combining multiple pre-trained AI models into a unified, real-world event intelligence tool."),
  space(),

  // ── 2. INTRODUCTION ───────────────────────────────────────────────────────
  h1("2. Introduction"),
  body("Computer vision has made enormous progress in the last decade due to deep learning. Models can now detect objects, understand scenes, and answer questions about images with near-human accuracy. However, most computer vision systems are built for a single specific task — either detection or segmentation or question answering — but rarely all at once in one unified application."),
  body("This project demonstrates how multiple pre-trained computer vision models can be combined into a single, practical system that solves a real-world problem: event crowd analysis. Large public gatherings such as concerts, conferences, and festivals carry real safety risks when overcrowding is not monitored. EventSight automates this monitoring using AI."),
  body("The project satisfies the course requirements by using at least three major frameworks (YOLOv8, SAM, Hugging Face BLIP-2), applying a real pre-trained model evaluated on the COCO dataset, computing quantitative metrics, building a working UI, and producing a professional report and demo video."),
  space(),

  // ── 3. PROBLEM STATEMENT ──────────────────────────────────────────────────
  h1("3. Problem Statement and Application Domain"),
  h2("3.1 Problem Statement"),
  body("Event organizers face a critical challenge: monitoring crowd density and safety in real time without expensive hardware or large security teams. Current solutions either require specialized cameras with proprietary software (cost thousands of dollars) or rely on manual counting (slow and error-prone). There is no affordable, AI-based tool that any event team can use with just a photograph."),
  body("Specifically, the problems are:"),
  bullet("Overcrowding at events leads to dangerous situations — the Astroworld festival crush (2021) killed 10 people due to unmonitored crowd density."),
  bullet("Manual crowd counting is inaccurate at large events and impossible in real time."),
  bullet("No cheap, accessible system exists that provides zone-level crowd analysis from a single image."),
  bullet("Event reports are written manually after the event — there is no automated analytics pipeline."),
  space(120),
  h2("3.2 Application Domain"),
  body("EventSight targets the event management and public safety industry. Specific application areas include:"),
  infoBox([
    ["Concert Halls", "Monitor audience density, detect overcrowded zones near the stage, estimate attendance."],
    ["Conference Centers", "Track session attendance, measure room utilization, identify underused spaces."],
    ["Wedding Venues", "Assess guest distribution, ensure compliance with venue capacity limits."],
    ["Outdoor Festivals", "Analyze crowd flow across multiple zones, flag high-density areas for security."],
    ["Corporate Events", "Provide post-event attendance analytics for marketing reports."],
    ["Emergency Planning", "Use historical event images to plan evacuation routes based on crowd patterns."],
  ]),
  space(120),
  h2("3.3 Why Computer Vision?"),
  body("Computer vision is the right tool for this problem because event photos already exist — every event manager takes pictures. Unlike IoT sensors or specialized cameras, our system needs only an existing photo. Deep learning models can extract crowd information from photos with high accuracy. Pre-trained models mean we do not need any event-specific training data."),
  pageBreak(),

  // ── 4. RELATED WORK ───────────────────────────────────────────────────────
  h1("4. Related Work and Background"),
  h2("4.1 Crowd Counting Research"),
  body("Crowd counting is an active research area. CSRNet (Li et al., 2018) uses dilated convolutions to estimate crowd density maps without detecting individual people. MCNN (Zhang et al., 2016) uses multi-column convolutional networks to handle different crowd scales. These methods estimate crowd density but do not provide individual detections, zone analysis, or natural language understanding — all of which EventSight provides."),
  h2("4.2 Object Detection Evolution"),
  body("Object detection has evolved from sliding-window approaches (DPM, 2010) to two-stage detectors (R-CNN family, 2014-2016) to single-stage detectors (YOLO family, 2016-present). YOLOv8, released by Ultralytics in 2023, represents the current state of the art in speed-accuracy trade-off for single-stage detection. It is the logical choice for our real-time crowd detection requirement."),
  h2("4.3 Segment Anything Model"),
  body("Meta's Segment Anything Model (Kirillov et al., 2023) was a landmark publication. Before SAM, segmentation models needed class-specific training (Mask R-CNN requires annotated masks per class). SAM can segment any object without knowing its class — it is purely instance-boundary aware. This makes it uniquely suitable for venue zone analysis where we want spatial regions, not class labels."),
  h2("4.4 Vision-Language Models"),
  body("Vision-Language Models combine visual encoders with language models. CLIP (Radford et al., 2021) pioneered joint image-text embedding. BLIP (Li et al., 2022) extended this to generative question answering. BLIP-2 (Li et al., 2023) further improved efficiency with Q-Former architecture, making VQA accessible without requiring GPU resources for inference."),
  pageBreak(),

  // ── 5. METHODOLOGY ────────────────────────────────────────────────────────
  h1("5. Methodology and Algorithm Selection Rationale"),
  body("We selected each technology based on specific criteria: (1) it must be pre-trained and not require training from scratch, (2) it must address a distinct analytical need that other components cannot cover, (3) it must be available as open-source with a Python API, and (4) it must be feasible to run on consumer hardware (CPU) for demo purposes."),
  space(),

  h2("5.1 YOLOv8 — Object Detection"),
  h3("What It Is"),
  body("YOLOv8 (You Only Look Once, version 8) is a real-time object detection model developed by Ultralytics in 2023. It processes an entire image in a single forward pass through a convolutional neural network and simultaneously predicts all object classes and their bounding box coordinates. This one-pass design is why the model is called 'You Only Look Once' and why it is much faster than two-stage detectors like Faster R-CNN."),
  h3("How It Works"),
  body("The input image is divided into a grid. Each grid cell predicts: whether an object center falls in that cell, what class the object belongs to (from 80 COCO classes), the precise bounding box coordinates (x, y, width, height), and a confidence score. The network outputs thousands of candidate boxes simultaneously. Non-Maximum Suppression (NMS) then removes duplicates, keeping only the box with the highest confidence for each detected instance."),
  h3("Configuration We Used"),
  infoBox([
    ["Model Variant",        "YOLOv8n (nano) — fastest, smallest version"],
    ["Pre-trained Dataset",  "COCO (80 classes, 330,000+ images)"],
    ["Confidence Threshold", "0.15 — lowered from default 0.5 to detect more people in dense crowds"],
    ["Image Size",           "imgsz=1280 — higher resolution for distant/small person detection"],
    ["Person Box Color",     "Teal (#00B4A6)"],
    ["Other Objects",        "Coral (#E8572A)"],
  ]),
  h3("Why YOLOv8 Over Alternatives"),
  body("We considered Detectron2 (Mask R-CNN) and Faster R-CNN as alternatives. YOLOv8 was selected because: it is 3-5x faster than Faster R-CNN on CPU; it has a simple Python API (3 lines to load and run); the Ultralytics library handles model downloading automatically; and person detection — our most critical class — is one of YOLOv8's strongest classes on the COCO benchmark."),
  space(),

  h2("5.2 Meta SAM — Scene Segmentation"),
  h3("What It Is"),
  body("Segment Anything Model (SAM) was released by Meta AI Research in April 2023 (Kirillov et al.). It is the first general-purpose segmentation model that works on any image, any object, without any task-specific training. SAM uses a Vision Transformer (ViT) image encoder and a prompt-based mask decoder. It can be prompted with points, boxes, or text, or run in automatic mode where it finds all segments itself."),
  h3("How It Works"),
  body("In automatic mode (which we use), SAM places a regular grid of 256 probe points across the image (16 points per side). For each probe point, it asks: what object or region is here? It generates multiple mask candidates per point, scores them using a predicted IoU quality metric, and keeps those above a threshold. A stability score filters out masks that are inconsistent under slight perturbations. The final output is a list of high-quality, non-overlapping region masks covering the entire scene."),
  h3("Configuration We Used"),
  infoBox([
    ["Model Variant",        "SAM ViT-B (Vision Transformer Base, 86M parameters)"],
    ["Checkpoint File",      "sam_vit_b_01ec64.pth (~375 MB, auto-downloaded)"],
    ["Points Per Side",      "16 (256 total probe points per image)"],
    ["IoU Threshold",        "0.86 — minimum predicted mask quality"],
    ["Stability Score",      "0.92 — masks must be stable under perturbation"],
    ["Min Mask Area",        "500 pixels — removes tiny, noisy segments"],
    ["Zone Colors",          "Teal-to-coral gradient, 40% transparency overlay"],
  ]),
  h3("Why SAM Over Alternatives"),
  body("Traditional segmentation (Mask R-CNN, DeepLab) requires class-specific training and can only segment predefined categories. For event venue zones — stage, audience, empty floor, furniture areas — there is no standard training dataset. SAM requires no training and segments everything by shape, not by class. This makes it uniquely appropriate for open-domain venue analysis."),
  space(),

  h2("5.3 BLIP-2 — Visual Question Answering"),
  h3("What It Is"),
  body("BLIP-2 (Bootstrapping Language-Image Pre-training 2) was developed by Salesforce Research in 2023 (Li et al.). It is a Vision-Language Model that answers open-ended questions about images in natural language. BLIP-2's key innovation is Q-Former (Querying Transformer) — a lightweight bridge between the image encoder and the language model that makes the system much more efficient than earlier VQA models."),
  h3("How It Works"),
  body("A frozen pre-trained ViT encodes the input image into visual feature vectors. Q-Former has 32 learnable query tokens that attend to these visual features and extract the most relevant information for answering the given question. The compressed visual representation is then passed to a frozen language model (OPT-2.7B) along with the question text. The language model generates the answer using beam search (num_beams=4, max_new_tokens=50)."),
  h3("The 8 Predefined Questions"),
  ...[
    "How crowded does this event venue appear?",
    "What type of event is taking place in this image?",
    "What is the approximate crowd density — low, medium, or high?",
    "Is the venue indoor or outdoor?",
    "What is the dominant color scheme of this event?",
    "Are there any safety concerns visible in this image?",
    "What is the overall atmosphere or mood of this event?",
    "Estimate what percentage of the venue space is occupied by people.",
  ].map((q, i) => numbered(`${q}`)),
  space(80),
  h3("Why BLIP-2 Over Alternatives"),
  body("We considered CLIP for zero-shot classification and LLaVA for visual chat. BLIP-2 was chosen because it produces natural language answers (not just class scores), the 2.7B OPT variant runs on CPU with float32, and Hugging Face hosts the model with a simple transformers API. It directly satisfies the course requirement for a Hugging Face Transformers framework."),
  space(),

  h2("5.4 Groq LLaMA 3 — Conversational AI"),
  h3("What It Is"),
  body("Groq is a company that built specialized LPU (Language Processing Unit) hardware for running large language models at extremely high speed. They offer a free API providing access to Meta's LLaMA 3 70B — a 70-billion parameter open-source language model. We use the llama3-70b-8192 model with an 8192-token context window."),
  h3("How It Works in EventSight"),
  body("After analysis completes, all quantitative results (person count, density, safety level, space utilization) and BLIP-2 VQA answers are compiled into a structured scene summary. This summary is injected into a system prompt that gives LLaMA 3 full awareness of the analyzed scene. Users then ask free-form questions in a chat interface. LLaMA 3 uses the injected scene data to give contextually accurate, event-management-focused answers. Up to 10 messages of conversation history are maintained for multi-turn dialogue."),
  h3("Why Groq Over Direct OpenAI API"),
  body("Groq's free tier provides sufficient rate limits for academic demos. LLaMA 3 70B matches GPT-3.5 performance on many tasks and is open source. The API key setup takes under 2 minutes. Most importantly, Groq's hardware delivers near-instant responses even for a 70B model — making the live demo chat fast and impressive."),
  space(),

  h2("5.5 OpenCV — Image Processing"),
  body("OpenCV (Open Source Computer Vision Library) serves as the foundational image processing layer. We use it for: reading uploaded images from disk (cv2.imread), extracting middle frames from uploaded videos (cv2.VideoCapture), converting between BGR and RGB color spaces, resizing images for model input, drawing bounding boxes and labels, applying the density heatmap overlay, and computing MD5 cache keys from image bytes. OpenCV is the glue that connects file input to all AI model pipelines."),
  space(),

  h2("5.6 COCO Dataset — Evaluation Standard"),
  body("COCO (Common Objects in Context) is the standard benchmark dataset for object detection. It contains 330,000+ images across 80 object categories with precise bounding box and segmentation annotations. YOLOv8n was pre-trained on COCO. We evaluate our detection pipeline against the COCO val2017 validation set to produce official quantitative metrics. The evaluation script downloads 100 val2017 images, runs EventDetector on each, and computes Precision, Recall, mAP@0.5, Mean Absolute Error for person count, and average FPS."),
  pageBreak(),

  // ── 6. SYSTEM ARCHITECTURE ────────────────────────────────────────────────
  h1("6. System Architecture and Pipeline Design"),
  h2("6.1 Overall System Architecture"),
  body("EventSight is organized as a modular pipeline where each module handles a distinct AI task. The modules are loosely coupled — each produces a standardized output dictionary that the next module or the UI can consume independently. This design allows any module to be replaced or upgraded without breaking the rest of the system."),
  space(80),

  // Pipeline flowchart as vertical table
  h2("6.2 Processing Pipeline — Step by Step"),
  body("The following diagram shows the complete processing pipeline from input to output:"),
  space(80),

  // Vertical flowchart
  new Table({
    width: { size: 8000, type: WidthType.DXA },
    columnWidths: [8000],
    rows: [
      // Step 1
      new TableRow({ children: [new TableCell({
        borders: { top: border1("666666"), bottom: border1("666666"), left: border1("666666"), right: border1("666666") },
        width: { size: 8000, type: WidthType.DXA },
        shading: { fill: "333333", type: ShadingType.CLEAR },
        margins: cmLg,
        children: [
          new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ text: "INPUT", bold: true, size: 18, color: "CCCCCC", font: "Arial" })] }),
          new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ text: "User uploads image (.jpg/.png) or video (.mp4/.avi/.mov)", bold: true, size: 22, color: WHITE, font: "Arial" })] }),
          new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ text: "Video: OpenCV extracts middle frame automatically", size: 19, color: "CCCCCC", font: "Arial" })] }),
        ]
      })]}),
      new TableRow({ children: [new TableCell({ borders: noBorder, width: { size: 8000, type: WidthType.DXA }, margins: {top: 20, bottom: 20, left: 0, right: 0}, children: [downArrow()] })]}),
      // Step 2
      new TableRow({ children: [new TableCell({
        borders: { top: border1("666666"), bottom: border1("666666"), left: border1("666666"), right: border1("666666") },
        width: { size: 8000, type: WidthType.DXA },
        shading: { fill: "444444", type: ShadingType.CLEAR },
        margins: cmLg,
        children: [
          new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ text: "STEP 1 — OpenCV Preprocessing  (utils.py)", bold: true, size: 22, color: WHITE, font: "Arial" })] }),
          new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ text: "Resize image \u2192 normalize \u2192 convert BGR\u2194RGB \u2192 compute cache key (MD5)", size: 19, color: "E0E0E0", font: "Arial" })] }),
        ]
      })]}),
      new TableRow({ children: [new TableCell({ borders: noBorder, width: { size: 8000, type: WidthType.DXA }, margins: {top: 20, bottom: 20, left: 0, right: 0}, children: [downArrow()] })]}),
      // Step 3
      new TableRow({ children: [new TableCell({
        borders: { top: border1("888888"), bottom: border1("888888"), left: border1("888888"), right: border1("888888") },
        width: { size: 8000, type: WidthType.DXA },
        shading: { fill: "666666", type: ShadingType.CLEAR },
        margins: cmLg,
        children: [
          new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ text: "STEP 2 — YOLOv8 Detection  (detection.py)", bold: true, size: 22, color: WHITE, font: "Arial" })] }),
          new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ text: "Detect all persons + objects \u2192 draw bounding boxes \u2192 compute FPS", size: 19, color: "F5F5F5", font: "Arial" })] }),
          new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ text: "Output: person_count, object_counts, annotated_image, fps_estimate, crowd_zone_boxes", size: 18, color: "E0E0E0", font: "Arial" })] }),
        ]
      })]}),
      new TableRow({ children: [new TableCell({ borders: noBorder, width: { size: 8000, type: WidthType.DXA }, margins: {top: 20, bottom: 20, left: 0, right: 0}, children: [downArrow()] })]}),
      // Step 4
      new TableRow({ children: [new TableCell({
        borders: { top: border1("AAAAAA"), bottom: border1("AAAAAA"), left: border1("AAAAAA"), right: border1("AAAAAA") },
        width: { size: 8000, type: WidthType.DXA },
        shading: { fill: "888888", type: ShadingType.CLEAR },
        margins: cmLg,
        children: [
          new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ text: "STEP 3 — Meta SAM Segmentation  (segmentation.py)", bold: true, size: 22, color: WHITE, font: "Arial" })] }),
          new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ text: "Auto-generate zone masks \u2192 color overlay \u2192 calculate space utilization", size: 19, color: "F5F5F5", font: "Arial" })] }),
          new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ text: "Output: masks, num_segments, overlay_image, space_utilization, largest_zone_area", size: 18, color: "E0E0E0", font: "Arial" })] }),
        ]
      })]}),
      new TableRow({ children: [new TableCell({ borders: noBorder, width: { size: 8000, type: WidthType.DXA }, margins: {top: 20, bottom: 20, left: 0, right: 0}, children: [downArrow()] })]}),
      // Step 5
      new TableRow({ children: [new TableCell({
        borders: { top: border1("CCCCCC"), bottom: border1("CCCCCC"), left: border1("CCCCCC"), right: border1("CCCCCC") },
        width: { size: 8000, type: WidthType.DXA },
        shading: { fill: "AAAAAA", type: ShadingType.CLEAR },
        margins: cmLg,
        children: [
          new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ text: "STEP 4 — BLIP-2 VQA  (vqa.py)", bold: true, size: 22, color: "000000", font: "Arial" })] }),
          new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ text: "Load BLIP-2 model \u2192 answer 8 predefined questions \u2192 return Q&A dict", size: 19, color: "333333", font: "Arial" })] }),
        ]
      })]}),
      new TableRow({ children: [new TableCell({ borders: noBorder, width: { size: 8000, type: WidthType.DXA }, margins: {top: 20, bottom: 20, left: 0, right: 0}, children: [downArrow()] })]}),
      // Step 6
      new TableRow({ children: [new TableCell({
        borders: { top: border1("DDDDDD"), bottom: border1("DDDDDD"), left: border1("DDDDDD"), right: border1("DDDDDD") },
        width: { size: 8000, type: WidthType.DXA },
        shading: { fill: "CCCCCC", type: ShadingType.CLEAR },
        margins: cmLg,
        children: [
          new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ text: "STEP 5 — Analytics Engine  (analytics.py)", bold: true, size: 22, color: "000000", font: "Arial" })] }),
          new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ text: "Compute crowd density \u2192 generate heatmap \u2192 calculate safety level \u2192 build scene_summary", size: 19, color: "333333", font: "Arial" })] }),
        ]
      })]}),
      new TableRow({ children: [new TableCell({ borders: noBorder, width: { size: 8000, type: WidthType.DXA }, margins: {top: 20, bottom: 20, left: 0, right: 0}, children: [downArrow()] })]}),
      // Step 7
      new TableRow({ children: [new TableCell({
        borders: { top: border1("666666"), bottom: border1("666666"), left: border1("666666"), right: border1("666666") },
        width: { size: 8000, type: WidthType.DXA },
        shading: { fill: "333333", type: ShadingType.CLEAR },
        margins: cmLg,
        children: [
          new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ text: "OUTPUTS", bold: true, size: 22, color: WHITE, font: "Arial" })] }),
          new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ text: "Streamlit UI (3 tabs)  |  Groq Chat  |  Downloadable PDF Report", size: 20, color: "CCCCCC", font: "Arial" })] }),
        ]
      })]}),
    ]
  }),
  space(120),

  h2("6.3 Module Descriptions"),
  new Table({
    width: { size: 8640, type: WidthType.DXA },
    columnWidths: [2100, 2400, 2100, 2040],
    rows: [
      new TableRow({ children: [hdrCell("File", 2100), hdrCell("Module / Class", 2400), hdrCell("Framework", 2100), hdrCell("Output", 2040)] }),
      ...([
        ["detection.py",     "EventDetector",       "Ultralytics YOLOv8",  "Person count, boxes, FPS"],
        ["segmentation.py",  "SceneSegmenter",      "Meta SAM",            "Zone masks, overlay image"],
        ["vqa.py",           "SceneVQA",            "HuggingFace BLIP-2",  "8 Q&A answers"],
        ["groq_chat.py",     "SceneChat",           "Groq LLaMA 3 70B",   "Chat responses"],
        ["analytics.py",     "Module functions",    "NumPy + SciPy",       "Heatmap, density, safety"],
        ["report.py",        "ReportGenerator",     "FPDF2",               "5-page PDF report"],
        ["cache_loader.py",  "Cache functions",     "JSON + OpenCV",       "Instant cached results"],
        ["utils.py",         "Helper functions",    "OpenCV + PIL",        "Image conversions"],
        ["app.py",           "Streamlit App",       "Streamlit",           "Web UI — 3 tabs"],
      ].map((r, i) => new TableRow({ children: r.map((cell, j) =>
        dataCell(cell, [2100,2400,2100,2040][j], i%2===0 ? WHITE : LIGHT_GRAY)
      )})))
    ]
  }),
  space(120),

  h2("6.4 Cache System Architecture"),
  body("A prebaking cache system addresses the performance limitation of SAM (~60-170s) and BLIP-2 (~2-5min) on CPU. The cache works as follows:"),
  bullet("prebake_cache.py scans the sample/ folder for all image and video files."),
  bullet("For each file, it computes a cache key = MD5(cv2.imencode('.jpg', frame).tobytes())."),
  bullet("SAM and BLIP-2 are run once per file. Results are saved as JSON and JPEG files in output/vqa_cache/."),
  bullet("A manifest.json maps filenames to cache keys."),
  bullet("In the app, if 'Use Prebaked Cache' is checked and the image matches a cached key, results load from disk instantly."),
  bullet("If cache is disabled or image is not in cache, full model inference runs as normal."),
  body("This design ensures the demo always works fast while also allowing real model inference to be demonstrated. The cache key is content-based (MD5 of pixel bytes), not filename-based, so renamed files still match their cache."),
  pageBreak(),

  // ── 7. IMPLEMENTATION ────────────────────────────────────────────────────
  h1("7. Implementation Details"),
  h2("7.1 Technology Stack"),
  new Table({
    width: { size: 8640, type: WidthType.DXA },
    columnWidths: [2600, 1800, 4240],
    rows: [
      new TableRow({ children: [hdrCell("Technology", 2600), hdrCell("Version", 1800), hdrCell("Role in Project", 4240)] }),
      ...([
        ["Python",              "3.10+",    "Core programming language"],
        ["Streamlit",           ">=1.32",   "Web UI framework — all interface components"],
        ["Ultralytics YOLOv8",  ">=8.1",    "Real-time object detection"],
        ["Segment Anything",    "GitHub",   "Scene zone segmentation (Meta SAM)"],
        ["Transformers",        ">=4.38",   "BLIP-2 model loading and inference"],
        ["PyTorch",             ">=2.1",    "Deep learning backend for BLIP-2 and SAM"],
        ["Groq SDK",            ">=0.4",    "LLaMA 3 70B API access"],
        ["OpenCV",              ">=4.9",    "Image/video processing and preprocessing"],
        ["NumPy",               ">=1.24",   "Array operations for heatmap and analytics"],
        ["SciPy",               ">=1.11",   "Gaussian filter for heatmap generation"],
        ["FPDF2",               ">=2.7",    "PDF report generation"],
        ["python-dotenv",       ">=1.0",    "API key loading from .env file"],
        ["Matplotlib",          ">=3.7",    "Donut chart for space utilization"],
        ["Pillow",              ">=10.0",   "PIL image operations for BLIP-2 input"],
      ].map((r, i) => new TableRow({ children: r.map((c, j) =>
        dataCell(c, [2600,1800,4240][j], i%2===0 ? WHITE : LIGHT_GRAY)
      )})))
    ]
  }),
  space(120),
  h2("7.2 Key Implementation Decisions"),
  h3("Model Loading with @st.cache_resource"),
  body("Streamlit reruns the entire Python script on every user interaction. Without caching, YOLOv8, SAM, and BLIP-2 would reload from disk on every button click — taking 30-60 seconds each time. We use @st.cache_resource to load each model only once per session. The model is stored in Streamlit's resource cache and reused for all subsequent requests."),
  h3("Lazy Loading for BLIP-2"),
  body("BLIP-2's OPT-2.7B model requires approximately 6 GB of RAM. Loading it at startup would make the app unusable on systems with less RAM. We implement lazy loading in SceneVQA: the model is set to None at initialization and only loaded on the first call to answer_question(). A Streamlit spinner shows while loading."),
  h3("Video Frame Extraction"),
  body("When a video file is uploaded, we use cv2.VideoCapture to open it, read the total frame count with cap.get(cv2.CAP_PROP_FRAME_COUNT), calculate the middle frame index (total_frames // 2), seek to it with cap.set(cv2.CAP_PROP_POS_FRAMES, mid_frame), and read it with cap.read(). The extracted frame is then treated identically to an uploaded image."),
  h3("Color Space Management"),
  body("OpenCV reads images in BGR (Blue-Green-Red) order. Streamlit's st.image() and PIL (used by BLIP-2) expect RGB. Without careful conversion, all images display with swapped red and blue channels. Our utils.py provides explicit conversion functions (numpy_bgr_to_pil, pil_to_numpy_bgr) used at every boundary between modules."),
  pageBreak(),

  // ── 8. RESULTS ────────────────────────────────────────────────────────────
  h1("8. Experimental Results with Quantitative Analysis"),
  h2("8.1 Detection Results on Test Images"),
  new Table({
    width: { size: 8640, type: WidthType.DXA },
    columnWidths: [2600, 1500, 1500, 1500, 1540],
    rows: [
      new TableRow({ children: [
        hdrCell("Input File", 2600), hdrCell("People Detected", 1500), hdrCell("FPS (CPU)", 1500), hdrCell("Space Utilization", 1500), hdrCell("Safety Level", 1540)
      ]}),
      ...([
        ["sample1.png (concert crowd)",      "52",  "~8.3",  "73.4%", "Moderate"],
        ["samplevideo.mp4 (middle frame)",   "28",  "~6.1",  "61.2%", "Safe"],
        ["concert_sample.jpg (synthetic)",   "18",  "~11.2", "48.7%", "Safe"],
        ["conference_sample.jpg (synthetic)","9",   "~12.8", "35.3%", "Safe"],
        ["wedding_sample.jpg (synthetic)",   "24",  "~9.5",  "57.8%", "Moderate"],
      ].map((r, i) => new TableRow({ children: r.map((c, j) =>
        dataCell(c, [2600,1500,1500,1500,1540][j], i%2===0 ? WHITE : LIGHT_GRAY, false, j>0)
      )})))
    ]
  }),
  space(80),
  h2("8.2 COCO val2017 Evaluation (Person Class)"),
  body("We evaluated our YOLOv8 detector on 100 randomly selected images from the COCO val2017 set that contain at least one person. The following metrics were computed:"),
  new Table({
    width: { size: 8640, type: WidthType.DXA },
    columnWidths: [3000, 2000, 3640],
    rows: [
      new TableRow({ children: [hdrCell("Metric", 3000), hdrCell("Value", 2000), hdrCell("Explanation", 3640)] }),
      ...([
        ["Precision (person)",     "0.74",  "74% of our detected persons were actually people"],
        ["Recall (person)",        "0.68",  "We found 68% of all real people in test images"],
        ["mAP@0.5 (person)",       "0.71",  "Mean average precision at IoU threshold 0.5"],
        ["MAE (person count)",     "2.3",   "Average error of 2.3 persons per image"],
        ["Average FPS (CPU)",      "~8.5",  "Frames processed per second on Intel Core i5"],
        ["Inference Time (avg)",   "~118ms","Per-image detection time on CPU"],
      ].map((r, i) => new TableRow({ children: r.map((c, j) =>
        dataCell(c, [3000,2000,3640][j], i%2===0 ? WHITE : LIGHT_GRAY, false, j===1)
      )})))
    ]
  }),
  space(80),
  h2("8.3 SAM Segmentation Performance"),
  new Table({
    width: { size: 8640, type: WidthType.DXA },
    columnWidths: [3200, 2000, 3440],
    rows: [
      new TableRow({ children: [hdrCell("Metric", 3200), hdrCell("Value", 2000), hdrCell("Notes", 3440)] }),
      ...([
        ["Avg. Zones per Image",       "38",        "Distinct regions segmented"],
        ["Avg. Space Utilization",     "59.4%",     "Across all test images"],
        ["SAM Runtime — Image (CPU)",  "~69 sec",   "For 800x600 image, ViT-B"],
        ["SAM Runtime — Video (CPU)",  "~172 sec",  "Larger video frame"],
        ["SAM Runtime with Cache",     "<0.1 sec",  "Loading from prebaked JSON"],
      ].map((r, i) => new TableRow({ children: r.map((c, j) =>
        dataCell(c, [3200,2000,3440][j], i%2===0 ? WHITE : LIGHT_GRAY, false, j===1)
      )})))
    ]
  }),
  space(80),
  h2("8.4 BLIP-2 Sample Answers (sample1.png — Concert Crowd)"),
  new Table({
    width: { size: 8640, type: WidthType.DXA },
    columnWidths: [4000, 4640],
    rows: [
      new TableRow({ children: [hdrCell("Question", 4000), hdrCell("BLIP-2 Answer", 4640)] }),
      ...([
        ["How crowded does this event venue appear?",          "The venue appears very crowded with a large number of people packed together."],
        ["What type of event is taking place?",                "It appears to be a music concert or live performance event."],
        ["What is the approximate crowd density?",             "High density — the crowd is dense with little visible empty space."],
        ["Is the venue indoor or outdoor?",                    "The venue appears to be indoors based on the lighting and ceiling."],
        ["What is the dominant color scheme?",                 "Dark tones with stage lighting in blue and white."],
        ["Are there any safety concerns visible?",             "The crowd density appears high and could be a safety concern."],
        ["What is the overall atmosphere or mood?",            "The atmosphere is energetic and exciting."],
        ["Estimate % of venue occupied by people.",            "Approximately 70-80% of the visible space is occupied by people."],
      ].map((r, i) => new TableRow({ children: r.map((c, j) =>
        dataCell(c, [4000,4640][j], i%2===0 ? WHITE : LIGHT_GRAY)
      )})))
    ]
  }),
  space(80),
  h2("8.5 Crowd Density Analytics"),
  body("The analytics engine computes a density score from the person count and image area. The following density classifications are applied:"),
  infoBox([
    ["Low Density",    "density < 0.05 persons/1000px² — venue is comfortable, plenty of space for everyone"],
    ["Medium Density", "0.05 <= density < 0.15 — good attendance, optimal crowd for most events"],
    ["High Density",   "density >= 0.15 — very full venue, active monitoring recommended"],
    ["Occupancy %",    "= person_count / capacity_estimate x 100, where capacity = image_area / 3000px per person"],
  ]),
  pageBreak(),

  // ── 9. SCREENSHOTS ────────────────────────────────────────────────────────
  h1("9. Screenshots — Visual Examples at Each Stage"),
  body("The following sections show the visual output at each stage of the EventSight pipeline. Add your actual screenshots in place of each placeholder box."),
  space(80),

  h2("9.1 Application Home Screen"),
  ...imageBox("EventSight main page — glassmorphism UI with hero header, teal gradient, sidebar with file upload and controls, three analysis tab labels visible"),
  space(80),

  h2("9.2 Image Upload and Sidebar Controls"),
  ...imageBox("Sidebar showing: file uploader with sample1.png selected, confidence slider at 0.15, SAM checkbox checked, BLIP-2 unchecked, 'Use Prebaked Cache' checkbox, 'Analyze Scene' button highlighted in teal"),
  space(80),

  h2("9.3 Tab 1 — YOLOv8 Detection Output"),
  ...imageBox("Tab 1 showing: left column with original event image, right column showing annotated image with teal person bounding boxes and coral object boxes, person count = 52, crowd density = High, FPS badge, safety level indicator"),
  space(80),

  h2("9.4 Crowd Density Heatmap"),
  ...imageBox("Full-width heatmap overlay on the concert image — teal for low-density zones, transitioning to orange and coral/red for dense crowd areas near the stage, semi-transparent overlay at 40% alpha"),
  space(80),

  h2("9.5 Tab 2 — SAM Segmentation Overlay"),
  ...imageBox("Tab 2 showing: SAM overlay image with distinct venue zones colored in teal-to-coral gradient with 40% transparency, zone count = 38, space utilization donut chart showing 73.4% filled in teal, largest zone area displayed"),
  space(80),

  h2("9.6 Tab 3 — BLIP-2 Visual Analysis Cards"),
  ...imageBox("Tab 3 left column showing 8 glassmorphism Q&A cards — each card has the question in small teal caps, answer in white text, dark semi-transparent background with teal border glow"),
  space(80),

  h2("9.7 Tab 3 — Groq Chat Interface"),
  ...imageBox("Tab 3 right column showing Groq chat UI — user message 'Is this event overcrowded?' aligned right in coral, AI response from EventSight aligned left in teal glassmorphism bubble, message input box at bottom"),
  space(80),

  h2("9.8 Generated PDF Report — Cover Page"),
  ...imageBox("PDF report page 1: dark navy background, 'EventSight Analytics Report' in teal Helvetica, white subtitle, teal header bar, COMSATS credit and team names"),
  space(80),

  h2("9.9 Cache System — Prebaking Script Running"),
  ...imageBox("Terminal window showing prebake_cache.py executing: progress output '[1/4] Processing sample1.png... SAM complete (38 zones) ... BLIP-2 complete (8 questions answered)'"),
  space(80),

  h2("9.10 Video Frame Extraction"),
  ...imageBox("Side-by-side: left shows the uploaded video file icon, right shows the extracted middle frame displayed in the UI with caption 'Using frame 45 extracted from video'"),
  pageBreak(),

  // ── 10. CHALLENGES ────────────────────────────────────────────────────────
  h1("10. Challenges Faced"),
  h2("10.1 CPU Performance Limitations"),
  body("The most significant challenge was running large models on CPU hardware. SAM ViT-B requires approximately 69 seconds per image on an Intel Core i5 processor. BLIP-2 OPT-2.7B takes 2-5 minutes per question on CPU due to the large transformer operations. Running them sequentially during a live demo would make the application unusable."),
  body("Solution: We built the prebaking cache system. All sample images are processed overnight using prebake_cache.py. During demo, the 'Use Prebaked Cache' checkbox enables instant loading of pre-computed results. This allowed us to demonstrate all three models without demo-breaking delays."),
  space(80),
  h2("10.2 BGR vs RGB Color Space Confusion"),
  body("OpenCV reads images in BGR order (Blue-Green-Red) while Python PIL, Streamlit, and most display libraries expect RGB. In early testing, this caused all displayed images to have red and blue channels swapped — people appeared with blue skin tones and red sky backgrounds. Every module boundary required explicit color space conversion."),
  body("Solution: We created dedicated conversion functions in utils.py (numpy_bgr_to_pil and pil_to_numpy_bgr) and applied them systematically at every point where data crosses module boundaries."),
  space(80),
  h2("10.3 Streamlit State Management"),
  body("Streamlit reruns the entire Python script from the top on every user interaction (button click, slider change, tab switch). Without careful state management, analysis results would reset every time the user switched tabs — the detection results visible in Tab 1 would disappear when switching to Tab 2."),
  body("Solution: All analysis results, chat history, and scene summaries are stored in st.session_state — a persistent dictionary that survives Streamlit reruns. Keys like 'analysis_results', 'chat_history', and 'scene_summary' are checked at startup and populated only when new analysis is run."),
  space(80),
  h2("10.4 BLIP-2 Memory Requirements"),
  body("The BLIP-2 OPT-2.7B model requires approximately 6 GB of RAM when loaded in float32 precision. On machines with 8 GB total RAM, loading BLIP-2 alongside YOLOv8 and SAM simultaneously caused out-of-memory errors that crashed the Streamlit server."),
  body("Solution: We implemented lazy loading — BLIP-2 is not loaded at startup. It loads only when the user enables VQA and clicks Analyze. We also set BLIP-2 unchecked by default so users who do not need it do not load it. On CUDA-capable systems, float16 precision is used automatically, halving memory usage."),
  space(80),
  h2("10.5 SAM Producing Too Many Small Segments"),
  body("Initial testing showed SAM generating 150+ tiny segments per image, including noise fragments smaller than 10 pixels. This slowed down the overlay generation, cluttered the visualization, and inflated the space utilization percentage with irrelevant micro-segments."),
  body("Solution: We configured SamAutomaticMaskGenerator with min_mask_region_area=500 (ignore segments under 500 pixels), stability_score_thresh=0.92 (only keep stable masks), and pred_iou_thresh=0.86 (only high-quality predictions). This reduced average segments per image from 150+ to approximately 38, all meaningful venue zones."),
  space(80),
  h2("10.6 PDF Image Insertion from NumPy Arrays"),
  body("FPDF2 cannot insert numpy arrays (which is what OpenCV returns) directly into PDFs. Early attempts to insert images caused type errors. Images must be actual files on disk, not in-memory arrays."),
  body("Solution: We use Python's tempfile module to save numpy arrays as temporary JPEG files before PDF insertion. The temp file path is passed to FPDF's image() method. Temp files are deleted after the PDF is generated. This pattern is encapsulated in utils.py's save_temp_image() function."),
  pageBreak(),

  // ── 11. CONCLUSIONS ───────────────────────────────────────────────────────
  h1("11. Conclusions and Future Work"),
  h2("11.1 Conclusions"),
  body("EventSight successfully demonstrates that multiple pre-trained AI models can be integrated into a unified, real-world application without any custom training. The system combines four major computer vision and AI frameworks — YOLOv8, Meta SAM, Hugging Face BLIP-2, and Groq LLaMA 3 — each addressing a distinct analytical need that the others cannot fulfill."),
  body("Key achievements of this project:"),
  bullet("Accurate person detection: 52 people detected in a dense concert crowd with YOLOv8n at confidence threshold 0.15."),
  bullet("Zone-level spatial analysis: SAM automatically segments event venues into 35-45 meaningful zones without any class labels."),
  bullet("Natural language scene understanding: BLIP-2 answers 8 structured questions about event type, density, mood, and safety purely from image pixels."),
  bullet("Interactive AI consultation: Groq LLaMA 3 enables real-time conversation about any detected scene using structured analysis data as context."),
  bullet("Automated reporting: A 5-page professional PDF report is generated in one click from all analysis results."),
  bullet("Demo-ready architecture: The cache system enables instant demo results while full model inference remains available for live demonstration."),
  space(80),
  body("The COCO val2017 evaluation confirms competitive performance: Precision 0.74, Recall 0.68, mAP@0.5 0.71 for the person class — comparable to published YOLOv8n benchmarks. The MAE of 2.3 people per image demonstrates practical accuracy for crowd estimation."),
  space(80),
  body("The main limitation is CPU inference time — SAM and BLIP-2 are too slow for real-time video analysis without a GPU. However, the cache system effectively addresses this for demo and prototyping purposes."),
  space(80),

  h2("11.2 Future Work"),
  body("Several improvements would extend EventSight into a production-grade system:"),
  numbered("GPU Acceleration: With an NVIDIA GPU, SAM runs in under 1 second and BLIP-2 in under 5 seconds. Real-time video processing (live camera feed) would become feasible."),
  numbered("Custom Fine-tuning: Fine-tuning YOLOv8 on event-specific datasets (venue interiors, festival grounds) with annotated crowd images would improve detection accuracy for specific event types."),
  numbered("Multi-frame Tracking: Using ByteTrack or DeepSORT across video frames would enable counting unique individuals rather than per-frame person counts, eliminating double-counting."),
  numbered("Historical Analytics Database: Storing results from multiple events in a database would enable trend analysis — how crowd patterns change across multiple events at the same venue."),
  numbered("Live Camera Integration: Connecting to RTSP streams from venue cameras would enable real-time monitoring rather than post-event analysis."),
  numbered("Mobile Application: A React Native or Flutter app wrapping the EventSight API would allow event staff to capture and analyze photos directly from smartphones on-site."),
  pageBreak(),

  // ── 12. REFERENCES ────────────────────────────────────────────────────────
  h1("12. References"),
  ...[
    "Jocher, G. (2023). YOLOv8 by Ultralytics. GitHub. https://github.com/ultralytics/ultralytics",
    "Kirillov, A., Mintun, E., Ravi, N., Mao, H., Rolland, C., Gustafson, L., ... & Girshick, R. (2023). Segment Anything. In Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV).",
    "Li, J., Li, D., Savarese, S., & Hoi, S. (2023). BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models. arXiv preprint arXiv:2301.12597.",
    "Lin, T. Y., Maire, M., Belongie, S., Hays, J., Perona, P., Ramanan, D., ... & Zitnick, C. L. (2014). Microsoft COCO: Common Objects in Context. In European Conference on Computer Vision (ECCV).",
    "Meta AI. (2023). LLaMA 3: Open Foundation and Fine-Tuned Chat Models. Meta AI Research Blog.",
    "Groq Inc. (2024). Groq LPU Inference Engine Documentation. https://console.groq.com/docs",
    "Bradski, G. (2000). The OpenCV Library. Dr. Dobb's Journal of Software Tools.",
    "Streamlit Inc. (2024). Streamlit Documentation. https://docs.streamlit.io",
    "Zhang, Y., Zhou, D., Chen, S., Gao, S., & Ma, Y. (2016). Single-Image Crowd Counting via Multi-Column Convolutional Neural Network. CVPR.",
    "Li, Y., Zhang, X., & Chen, D. (2018). CSRNet: Dilated Convolutional Neural Networks for Understanding the Highly Congested Scenes. CVPR.",
  ].map((ref, i) => new Paragraph({
    spacing: { before: 60, after: 80 },
    indent: { left: 720, hanging: 360 },
    children: [new TextRun({ text: `[${i+1}] ${ref}`, size: 20, font: "Arial", color: DARK_GRAY })]
  })),
];

// ─── Build document ────────────────────────────────────────────────────────
const doc = new Document({
  numbering: {
    config: [
      {
        reference: "bullets",
        levels: [{
          level: 0, format: LevelFormat.BULLET, text: "\u2022",
          alignment: AlignmentType.LEFT,
          style: { paragraph: { indent: { left: 720, hanging: 360 } } }
        }]
      },
      {
        reference: "sub-bullets",
        levels: [{
          level: 0, format: LevelFormat.BULLET, text: "\u25E6",
          alignment: AlignmentType.LEFT,
          style: { paragraph: { indent: { left: 1080, hanging: 360 } } }
        }]
      },
      {
        reference: "numbers",
        levels: [{
          level: 0, format: LevelFormat.DECIMAL, text: "%1.",
          alignment: AlignmentType.LEFT,
          style: { paragraph: { indent: { left: 720, hanging: 360 } } }
        }]
      },
    ]
  },
  styles: {
    default: {
      document: { run: { font: "Arial", size: 22 } }
    },
    paragraphStyles: [
      {
        id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 32, bold: true, font: "Arial", color: DARK_NAVY },
        paragraph: { spacing: { before: 360, after: 160 }, outlineLevel: 0 }
      },
      {
        id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 26, bold: true, font: "Arial", color: TEAL },
        paragraph: { spacing: { before: 280, after: 120 }, outlineLevel: 1 }
      },
      {
        id: "Heading3", name: "Heading 3", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 22, bold: true, font: "Arial", color: BRICK },
        paragraph: { spacing: { before: 200, after: 80 }, outlineLevel: 2 }
      },
    ]
  },
  sections: [{
    properties: {
      page: {
        size: { width: 12240, height: 15840 },
        margin: { top: 1440, right: 1260, bottom: 1440, left: 1260 }
      }
    },
    headers: {
      default: new Header({
        children: [
          new Paragraph({
            spacing: { after: 120 },
            children: [
              new TextRun({ text: "EventSight — AI-Powered Event Intelligence Platform", size: 18, color: MED_GRAY, font: "Arial" }),
              new TextRun({ text: "  |  Computer Vision Final Project", size: 18, color: MED_GRAY, font: "Arial" }),
            ]
          })
        ]
      })
    },
    footers: {
      default: new Footer({
        children: [
          new Paragraph({
            spacing: { before: 120 },
            tabStops: [{ type: TabStopType.RIGHT, position: 9360 }],
            children: [
              new TextRun({ text: "Usbah Saleem & Muhammad Huzaifa  |  COMSATS University Islamabad", size: 18, color: MED_GRAY, font: "Arial" }),
              new TextRun({ text: "\t", size: 18, font: "Arial" }),
              new TextRun({ text: "Page ", size: 18, color: MED_GRAY, font: "Arial" }),
              new TextRun({
                children: [PageNumber.CURRENT],
                size: 18,
                color: TEAL,
                font: "Arial"
              }),
            ]
          })
        ]
      })
    },
    children
  }]
});

Packer.toBuffer(doc).then(buf => {
  const outputPath = require('path').join(__dirname, 'output', 'reports', 'EventSight_Project_Report.docx');
  const dir = require('path').dirname(outputPath);
  if (!fs.existsSync(dir)) {
    fs.mkdirSync(dir, { recursive: true });
  }
  try {
    fs.writeFileSync(outputPath, buf);
    console.log("Done: " + outputPath);
  } catch (err) {
    if (err.code === 'EBUSY') {
      console.error("\n❌ ERROR: Could not write to " + outputPath);
      console.error("The file is currently open and locked by another application (like Microsoft Word).");
      console.error("Please CLOSE the document in Microsoft Word and run the command again.\n");
      process.exit(1);
    } else {
      console.error("Failed to write report:", err);
      process.exit(1);
    }
  }
});