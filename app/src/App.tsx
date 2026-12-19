import React, { useCallback, useMemo, useRef, useState } from "react";
import { Microscope } from "lucide-react";
import { ControlPanel } from "./components/ControlPanel";
import { PetriCanvas } from "./components/PetriCanvas";
import { MockColonyDetector, OnnxColonyDetector } from "./inference/detector";
import type { ColonyPoint, DetectorMode, ExecutionBackend } from "./types/colony";
import { calculateCfu } from "./utils/cfu";
import { createSamplePetriDataUrl, exportAnnotatedPng, exportColoniesCsv } from "./utils/export";

export const App: React.FC = () => {
  const [image, setImage] = useState<HTMLImageElement | null>(null);
  const [imageName, setImageName] = useState<string>("");
  const [points, setPoints] = useState<ColonyPoint[]>([]);
  const [history, setHistory] = useState<ColonyPoint[][]>([]);
  const [confidenceThreshold, setConfidenceThreshold] = useState<number>(0.35);

  const [mode, setMode] = useState<DetectorMode>("mock");
  const [backend, setBackend] = useState<ExecutionBackend | null>(null);
  const [inferenceMs, setInferenceMs] = useState<number | null>(null);
  const [isRunning, setIsRunning] = useState<boolean>(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [onnxFileName, setOnnxFileName] = useState<string | null>(null);

  const [dilutionInput, setDilutionInput] = useState<string>("1e-4");
  const [volumeInput, setVolumeInput] = useState<string>("0.1");

  const mockDetectorRef = useRef<MockColonyDetector>(new MockColonyDetector());
  const onnxDetectorRef = useRef<OnnxColonyDetector>(new OnnxColonyDetector());

  const runDetectionOnImage = useCallback(
    async (targetImage: HTMLImageElement, targetMode: DetectorMode) => {
      setIsRunning(true);
      setErrorMessage(null);
      try {
        const detector =
          targetMode === "mock" ? mockDetectorRef.current : onnxDetectorRef.current;
        const result = await detector.detect(targetImage, { minScore: 0.05 });
        setHistory((prev) => [...prev.slice(-19), points]);
        setPoints(result.points);
        setBackend(result.backend);
        setInferenceMs(result.inferenceMs);
      } catch (err) {
        setErrorMessage(err instanceof Error ? err.message : String(err));
      } finally {
        setIsRunning(false);
      }
    },
    [points]
  );

  const loadImageFromSrc = useCallback(
    (src: string, name: string) => {
      const img = new Image();
      img.onload = () => {
        setImage(img);
        setImageName(name);
        setHistory([]);
        setPoints([]);
        if (mode === "mock") {
          void runDetectionOnImage(img, "mock");
        }
      };
      img.src = src;
    },
    [mode, runDetectionOnImage]
  );

  const handleImageFileSelect = useCallback(
    (file: File) => {
      const objectUrl = URL.createObjectURL(file);
      const img = new Image();
      img.onload = () => {
        URL.revokeObjectURL(objectUrl);
        setImage(img);
        setImageName(file.name);
        setHistory([]);
        setPoints([]);
        if (mode === "mock") {
          void runDetectionOnImage(img, "mock");
        }
      };
      img.src = objectUrl;
    },
    [mode, runDetectionOnImage]
  );

  const handleLoadSampleImage = useCallback(() => {
    const dataUrl = createSamplePetriDataUrl(800);
    loadImageFromSrc(dataUrl, "sample_petri_dish.png");
  }, [loadImageFromSrc]);

  const handleOnnxFileSelect = useCallback(async (file: File) => {
    setErrorMessage(null);
    try {
      const buffer = await file.arrayBuffer();
      const activeBackend = await onnxDetectorRef.current.loadModel(
        buffer,
        `${file.name}-${file.size}-${file.lastModified}`
      );
      setOnnxFileName(file.name);
      setBackend(activeBackend);
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : String(err));
    }
  }, []);

  const handleAddPoint = useCallback((x: number, y: number) => {
    setPoints((current) => {
      setHistory((prev) => [...prev.slice(-19), current]);
      const nextPoint: ColonyPoint = {
        id: `manual-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
        x,
        y,
        confidence: 1.0,
        source: "manual"
      };
      return [...current, nextPoint];
    });
  }, []);

  const handleRemovePoint = useCallback((id: string) => {
    setPoints((current) => {
      setHistory((prev) => [...prev.slice(-19), current]);
      return current.filter((pt) => pt.id !== id);
    });
  }, []);

  const handleUndo = useCallback(() => {
    setHistory((prev) => {
      if (prev.length === 0) return prev;
      const previousState = prev[prev.length - 1];
      setPoints(previousState);
      return prev.slice(0, -1);
    });
  }, []);

  const visiblePoints = useMemo(
    () =>
      points.filter(
        (pt) => pt.source === "manual" || pt.confidence >= confidenceThreshold
      ),
    [points, confidenceThreshold]
  );

  const aiCount = useMemo(
    () => visiblePoints.filter((pt) => pt.source === "ai").length,
    [visiblePoints]
  );
  const manualCount = visiblePoints.length - aiCount;

  const cfuResult = useMemo(() => {
    const dilution = Number(dilutionInput);
    const volume = Number(volumeInput);
    return calculateCfu(visiblePoints.length, dilution, volume);
  }, [visiblePoints.length, dilutionInput, volumeInput]);

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      <header className="border-b border-slate-800/80 bg-slate-950/90 backdrop-blur">
        <div className="mx-auto flex max-w-7xl items-center justify-between px-4 py-3.5 sm:px-6">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-sky-500/15 text-sky-400 ring-1 ring-sky-500/30">
              <Microscope className="h-5 w-5" />
            </div>
            <div>
              <h1 className="text-lg font-bold tracking-tight text-white">ColonyVision-OS</h1>
              <p className="text-xs text-slate-400">
                Đếm khuẩn lạc đĩa Petri trực tiếp trên trình duyệt • ONNX Runtime Web + Human-in-the-Loop
              </p>
            </div>
          </div>

          <span className="hidden rounded-full border border-emerald-500/30 bg-emerald-500/10 px-3 py-1 text-xs font-medium text-emerald-300 sm:inline-flex">
            100% Client-Side Privacy
          </span>
        </div>
      </header>

      <main className="mx-auto grid max-w-7xl grid-cols-1 gap-6 px-4 py-6 sm:px-6 lg:grid-cols-12">
        <div className="lg:col-span-8">
          <PetriCanvas
            image={image}
            imageName={imageName}
            visiblePoints={visiblePoints}
            confidenceThreshold={confidenceThreshold}
            canUndo={history.length > 0}
            onConfidenceChange={setConfidenceThreshold}
            onImageFileSelect={handleImageFileSelect}
            onLoadSampleImage={handleLoadSampleImage}
            onAddPoint={handleAddPoint}
            onRemovePoint={handleRemovePoint}
            onUndo={handleUndo}
          />
        </div>

        <div className="lg:col-span-4">
          <ControlPanel
            mode={mode}
            backend={backend}
            inferenceMs={inferenceMs}
            isRunning={isRunning}
            errorMessage={errorMessage}
            onnxFileName={onnxFileName}
            hasImage={image !== null}
            totalCount={visiblePoints.length}
            aiCount={aiCount}
            manualCount={manualCount}
            dilutionInput={dilutionInput}
            volumeInput={volumeInput}
            cfuResult={cfuResult}
            onModeChange={(nextMode) => {
              setMode(nextMode);
              setErrorMessage(null);
            }}
            onOnnxFileSelect={(file) => void handleOnnxFileSelect(file)}
            onRunDetection={() => {
              if (image) void runDetectionOnImage(image, mode);
            }}
            onDilutionChange={setDilutionInput}
            onVolumeChange={setVolumeInput}
            onExportCsv={() => exportColoniesCsv(visiblePoints, cfuResult, imageName || "plate")}
            onExportPng={() => {
              if (image) exportAnnotatedPng(image, visiblePoints, cfuResult, imageName || "plate");
            }}
          />
        </div>
      </main>
    </div>
  );
};

export default App;
