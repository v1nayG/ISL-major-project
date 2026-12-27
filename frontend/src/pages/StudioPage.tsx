import { useCallback, useEffect, useRef, useState } from 'react';
import {
  Camera,
  Check,
  ChevronDown,
  Copy,
  Delete,
  Play,
  RotateCcw,
  Space,
  Square,
  Volume2,
} from 'lucide-react';
import {
  fetchDatasets,
  fetchEvaluations,
  speakText,
  translateText,
} from '../lib/api';
import type { DatasetItem, EvaluationItem, OverviewData } from '../types';
import type { StudioTab } from '../components/layout/SiteHeader';
import { Badge } from '../components/ui/badge';
import { EmptyState } from '../components/ui/empty-state';

interface StudioPageProps {
  overview: OverviewData | null;
  activeTab: StudioTab;
  onTabChange: (tab: StudioTab) => void;
}

interface TopPrediction {
  raw: string;
  localized: string;
  prob: number;
}

const QUICK_SIGNS = [
  { raw: 'HELLO', label: 'Hello' },
  { raw: 'THANK_YOU', label: 'Thank you' },
  { raw: 'GOOD_MORNING', label: 'Good morning' },
  { raw: 'HOW_ARE_YOU', label: 'How are you' },
  { raw: 'HELP', label: 'Help' },
  { raw: 'WATER', label: 'Water' },
];

/**
 * Calm, spacious SignBridge Studio matching the shadcnspace + affectUI Clean visual system:
 * - Left: 4:3 Camera Stage + attached Live Translated Voice Output card
 * - Right: Clean 2-card Inspector (Language & Mode, Recognition & Sign Composer + collapsible Tuning)
 */
export function StudioPage({ overview, activeTab, onTabChange }: StudioPageProps) {
  const [signLang, setSignLang] = useState<string>('isl');
  const [outputLang, setOutputLang] = useState<string>('hi');
  const [mode, setMode] = useState<string>('auto');
  const [autoSpeak, setAutoSpeak] = useState<boolean>(true);
  const [confTh, setConfTh] = useState<number>(overview?.conf_threshold ?? 0.75);
  const [dwellS, setDwellS] = useState<number>(overview?.dwell_seconds ?? 0.8);
  const [voiceRate, setVoiceRate] = useState<number>(1.0);

  const [canonicalText, setCanonicalText] = useState<string>('');
  const [translatedText, setTranslatedText] = useState<string>('');
  const [customSignInput, setCustomSignInput] = useState<string>('');
  const [copied, setCopied] = useState<boolean>(false);

  const [camRunning, setCamRunning] = useState<boolean>(false);
  const [camError, setCamError] = useState<string | null>(null);
  const [fps, setFps] = useState<number>(0);
  const [handCount, setHandCount] = useState<number>(0);
  const [liveStatus, setLiveStatus] = useState<string>('Idle');
  const [progress, setProgress] = useState<number>(0);
  const [topK, setTopK] = useState<TopPrediction[]>([]);

  const [evaluations, setEvaluations] = useState<EvaluationItem[]>(
    overview?.evaluations ?? [],
  );
  const [datasets, setDatasets] = useState<DatasetItem[]>([]);

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const wsRef = useRef<WebSocket | null>(null);
  const timerRef = useRef<number | null>(null);
  const lastFrameTimeRef = useRef<number>(performance.now());

  const cfgRef = useRef({ signLang, outputLang, mode, confTh, dwellS, autoSpeak, voiceRate });
  cfgRef.current = { signLang, outputLang, mode, confTh, dwellS, autoSpeak, voiceRate };

  useEffect(() => {
    if (activeTab === 'evaluation' && evaluations.length === 0) {
      fetchEvaluations().then(setEvaluations).catch(() => {});
    }
    if (activeTab === 'dataset' && datasets.length === 0) {
      fetchDatasets().then(setDatasets).catch(() => {});
    }
  }, [activeTab, evaluations.length, datasets.length]);

  useEffect(() => {
    if (!canonicalText.trim()) {
      setTranslatedText('');
      return;
    }
    let cancelled = false;
    translateText(canonicalText, outputLang, true).then((res) => {
      if (!cancelled) setTranslatedText(res.translated);
    });
    return () => {
      cancelled = true;
    };
  }, [canonicalText, outputLang]);

  const commitToken = useCallback(async (rawToken: string, isWord = true) => {
    const cleaned = rawToken.trim();
    if (!cleaned) return;

    setCanonicalText((prev) => {
      if (isWord) {
        const word = cleaned.replace(/_/g, ' ');
        const needsSpace = prev.length > 0 && !prev.endsWith(' ');
        return `${prev}${needsSpace ? ' ' : ''}${word} `;
      }
      return `${prev}${cleaned}`;
    });

    const cfg = cfgRef.current;
    if (cfg.autoSpeak) {
      const res = await translateText(cleaned, cfg.outputLang, true);
      if (res.translated) {
        await speakText(res.translated, cfg.outputLang, cfg.voiceRate);
      }
    }
  }, []);

  const stopCamera = useCallback(() => {
    if (timerRef.current !== null) {
      window.clearInterval(timerRef.current);
      timerRef.current = null;
    }
    if (wsRef.current) {
      wsRef.current.close();
      wsRef.current = null;
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    setCamRunning(false);
    setLiveStatus('Idle');
    setFps(0);
    setHandCount(0);
    setProgress(0);
  }, []);

  const startCamera = useCallback(async () => {
    setCamError(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: 'user' },
        audio: false,
      });
      streamRef.current = stream;
      setCamRunning(true);
      setLiveStatus('Starting camera...');

      const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
      const ws = new WebSocket(`${proto}//${window.location.host}/ws/recognize`);
      wsRef.current = ws;

      ws.onmessage = (ev) => {
        try {
          const data = JSON.parse(ev.data);
          if (data.ml_available === false) {
            setLiveStatus(data.status || 'Camera preview (ML backend offline)');
            return;
          }
          setHandCount(data.hand_count ?? 0);
          setProgress(data.progress ?? 0);
          setTopK(data.top_k ?? []);
          setLiveStatus(data.status ?? 'Tracking');

          if (data.committed_raw) {
            commitToken(data.committed_raw, Boolean(data.committed_is_word));
          }
        } catch {
          // ignore malformed packet
        }
      };

      requestAnimationFrame(() => {
        if (videoRef.current && streamRef.current) {
          videoRef.current.srcObject = streamRef.current;
          videoRef.current.play().catch(() => {});
        }
      });

      timerRef.current = window.setInterval(() => {
        const video = videoRef.current;
        const canvas = canvasRef.current;
        if (!video || !canvas || video.readyState < 2) return;

        const now = performance.now();
        const dt = Math.max((now - lastFrameTimeRef.current) / 1000, 0.001);
        lastFrameTimeRef.current = now;
        setFps((prev) => (prev > 0 ? prev * 0.8 + (1 / dt) * 0.2 : 1 / dt));

        if (ws.readyState === WebSocket.OPEN) {
          const ctx = canvas.getContext('2d');
          if (!ctx) return;
          canvas.width = 480;
          canvas.height = 360;
          ctx.save();
          ctx.scale(-1, 1);
          ctx.drawImage(video, -480, 0, 480, 360);
          ctx.restore();
          const b64 = canvas.toDataURL('image/jpeg', 0.72);
          const cfg = cfgRef.current;
          ws.send(
            JSON.stringify({
              frame: b64,
              sign_lang: cfg.signLang,
              output_lang: cfg.outputLang,
              mode: cfg.mode,
              conf_th: cfg.confTh,
              dwell_s: cfg.dwellS,
            }),
          );
        }
      }, 90);
    } catch (err) {
      setCamError(
        err instanceof Error
          ? err.message
          : 'Could not access webcam. Check browser camera permissions.',
      );
      stopCamera();
    }
  }, [commitToken, stopCamera]);

  useEffect(() => () => stopCamera(), [stopCamera]);

  const handleSpeakSentence = async () => {
    const textToSpeak = translatedText.trim() || canonicalText.trim();
    if (textToSpeak) {
      await speakText(textToSpeak, outputLang, voiceRate);
    }
  };

  const handleCopy = async () => {
    const textToCopy = translatedText.trim() || canonicalText.trim();
    if (!textToCopy) return;
    await navigator.clipboard.writeText(textToCopy);
    setCopied(true);
    setTimeout(() => setCopied(false), 1400);
  };

  const handleAddCustomSign = () => {
    const val = customSignInput.trim();
    if (!val) return;
    commitToken(val.toUpperCase(), true);
    setCustomSignInput('');
  };

  const signLanguages = overview?.sign_languages ?? [
    {
      key: 'isl',
      name: 'Indian Sign Language (ISL)',
      short: 'ISL',
      has_static: true,
      has_dynamic: true,
      default_output_lang: 'hi',
      static_labels: [],
      dynamic_labels: [],
    },
  ];
  const outputLanguages = overview?.output_languages ?? [
    { code: 'hi', name: 'Hindi (हिन्दी)' },
    { code: 'mr', name: 'Marathi (मराठी)' },
    { code: 'kn', name: 'Kannada (ಕನ್ನಡ)' },
    { code: 'ta', name: 'Tamil (தமிழ்)' },
    { code: 'te', name: 'Telugu (తెలుగు)' },
    { code: 'en', name: 'English (India)' },
  ];

  const curSpec = signLanguages.find((s) => s.key === signLang) ?? signLanguages[0];
  const modeOptions: { value: string; label: string }[] = [];
  if (curSpec?.has_static && curSpec?.has_dynamic) {
    modeOptions.push({ value: 'auto', label: 'Auto' });
  }
  if (curSpec?.has_static) {
    modeOptions.push({ value: 'static', label: 'Letters' });
  }
  if (curSpec?.has_dynamic) {
    modeOptions.push({ value: 'dynamic', label: 'Words' });
  }

  return (
    <main className="mx-auto w-full max-w-6xl px-4 pt-2 pb-12 sm:px-6">
      {/* Mobile tab switcher */}
      <div className="mb-5 grid grid-cols-3 rounded-full bg-neutral-100 p-1 md:hidden">
        {(
          [
            ['live', 'Live Studio'],
            ['evaluation', 'Evaluation'],
            ['dataset', 'Dataset'],
          ] as [StudioTab, string][]
        ).map(([val, label]) => (
          <button
            key={val}
            type="button"
            onClick={() => onTabChange(val)}
            className={`rounded-full py-1.5 text-xs font-medium ${
              activeTab === val ? 'bg-white text-[#030712] shadow-xs' : 'text-neutral-500'
            }`}
          >
            {label}
          </button>
        ))}
      </div>

      {/* ── LIVE STUDIO TAB ──────────────────────────────────────────────── */}
      {activeTab === 'live' && (
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-[1.45fr_1fr] lg:items-start">
          {/* Left Column: Camera Stage + Translated Voice Output */}
          <div className="space-y-4">
            <div className="overflow-hidden rounded-2xl border border-neutral-200 bg-white">
              <div className="flex h-14 items-center justify-between border-b border-neutral-200 px-5">
                <div className="flex items-center gap-2.5">
                  <span className="text-sm font-semibold text-[#030712]">Camera Stage</span>
                  <Badge
                    tone={camRunning ? 'success' : 'neutral'}
                    size="sm"
                    dot={!camRunning}
                    live={camRunning}
                  >
                    {camRunning ? 'Live' : 'Idle'}
                  </Badge>
                </div>

                <div className="flex items-center gap-3">
                  <span className="font-mono-tabular hidden text-xs text-neutral-500 sm:inline">
                    {fps > 0 ? `${fps.toFixed(1)} FPS` : '— FPS'} · {handCount} hands
                  </span>
                  {camRunning ? (
                    <button
                      type="button"
                      onClick={stopCamera}
                      className="inline-flex h-8 cursor-pointer items-center gap-1.5 rounded-full bg-red-50 px-3.5 text-xs font-medium text-red-700 transition hover:bg-red-100"
                    >
                      <Square className="h-3 w-3" />
                      <span>Stop</span>
                    </button>
                  ) : (
                    <button
                      type="button"
                      onClick={startCamera}
                      className="inline-flex h-8 cursor-pointer items-center gap-1.5 rounded-full bg-[#030712] px-3.5 text-xs font-medium text-white transition hover:bg-neutral-800"
                    >
                      <Play className="h-3 w-3" />
                      <span>Start Camera</span>
                    </button>
                  )}
                </div>
              </div>

              <div className="relative aspect-[4/3] w-full bg-neutral-50">
                {camRunning ? (
                  <>
                    <video
                      ref={videoRef}
                      muted
                      playsInline
                      className="h-full w-full -scale-x-100 object-cover"
                    />
                    <canvas ref={canvasRef} className="hidden" />
                    <div className="absolute right-4 bottom-4 left-4 flex items-center justify-between gap-2 rounded-full border border-neutral-200/80 bg-white/95 px-4 py-2 backdrop-blur-sm">
                      <span className="truncate text-xs font-medium text-[#030712]">
                        {liveStatus}
                      </span>
                      <span className="font-mono-tabular shrink-0 text-xs text-neutral-500">
                        {Math.round(progress * 100)}% dwell
                      </span>
                    </div>
                  </>
                ) : (
                  <div className="flex h-full w-full items-center justify-center p-8">
                    <EmptyState
                      bare
                      icon={<Camera className="h-4 w-4" />}
                      title={camError ? 'Camera access unavailable' : 'Camera inactive'}
                      text={
                        camError ||
                        'Start your webcam for live sign recognition, or test phrase translation & voice on the right.'
                      }
                      action={
                        <button
                          type="button"
                          onClick={startCamera}
                          className="inline-flex h-9 cursor-pointer items-center gap-2 rounded-full border border-neutral-200 bg-white px-4 text-xs font-medium text-[#030712] shadow-2xs transition hover:bg-neutral-50"
                        >
                          <Camera className="h-3.5 w-3.5" />
                          <span>Start Camera</span>
                        </button>
                      }
                    />
                  </div>
                )}
              </div>
            </div>

            {/* Translated Voice Output Card directly below webcam */}
            <div className="flex flex-col justify-between gap-4 rounded-2xl border border-neutral-200 bg-white p-5 sm:flex-row sm:items-center">
              <div className="min-w-0 flex-1">
                <div className="text-xs font-medium text-neutral-400">
                  Translated output ·{' '}
                  {outputLanguages.find((l) => l.code === outputLang)?.name ?? outputLang}
                </div>
                <div className="mt-1 text-2xl font-semibold tracking-tight text-[#030712] break-words">
                  {translatedText || (
                    <span className="text-base font-normal text-neutral-400">
                      Recognized signs translate and speak here...
                    </span>
                  )}
                </div>
                {canonicalText.trim() && (
                  <div className="font-mono-tabular mt-1 text-xs text-neutral-400">
                    Signs: {canonicalText.trim()}
                  </div>
                )}
              </div>

              <div className="flex shrink-0 items-center gap-2">
                <button
                  type="button"
                  onClick={handleCopy}
                  disabled={!translatedText && !canonicalText}
                  className="inline-flex h-9 cursor-pointer items-center gap-1.5 rounded-full border border-neutral-200 bg-white px-3.5 text-xs font-medium text-neutral-700 transition hover:bg-neutral-50 disabled:opacity-40"
                >
                  {copied ? <Check className="h-3.5 w-3.5" /> : <Copy className="h-3.5 w-3.5" />}
                  <span>{copied ? 'Copied' : 'Copy'}</span>
                </button>
                <button
                  type="button"
                  onClick={handleSpeakSentence}
                  disabled={!translatedText && !canonicalText}
                  className="inline-flex h-9 cursor-pointer items-center gap-1.5 rounded-full bg-[#030712] px-4 text-xs font-medium text-white transition hover:bg-neutral-800 disabled:opacity-40"
                >
                  <Volume2 className="h-3.5 w-3.5" />
                  <span>Speak</span>
                </button>
              </div>
            </div>
          </div>

          {/* Right Column: Clean 2-Card Inspector */}
          <div className="space-y-4">
            {/* Card 1: Language & Mode */}
            <div className="rounded-2xl border border-neutral-200 bg-white p-5">
              <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                <div>
                  <label className="mb-1.5 block text-xs font-medium text-neutral-500">
                    Sign Language
                  </label>
                  <select
                    value={signLang}
                    onChange={(e) => {
                      const next = e.target.value;
                      setSignLang(next);
                      const spec = signLanguages.find((s) => s.key === next);
                      if (spec) {
                        setOutputLang(spec.default_output_lang);
                        setMode(spec.has_dynamic ? 'auto' : 'static');
                      }
                    }}
                    className="h-9 w-full rounded-lg border border-neutral-200 bg-neutral-50/70 px-3 text-sm font-medium text-[#030712] outline-none focus:border-[#030712]"
                  >
                    {signLanguages.map((s) => (
                      <option key={s.key} value={s.key}>
                        {s.short}
                      </option>
                    ))}
                  </select>
                </div>

                <div>
                  <label className="mb-1.5 block text-xs font-medium text-neutral-500">
                    Voice Language
                  </label>
                  <select
                    value={outputLang}
                    onChange={(e) => setOutputLang(e.target.value)}
                    className="h-9 w-full rounded-lg border border-neutral-200 bg-neutral-50/70 px-3 text-sm font-medium text-[#030712] outline-none focus:border-[#030712]"
                  >
                    {outputLanguages.map((l) => (
                      <option key={l.code} value={l.code}>
                        {l.name}
                      </option>
                    ))}
                  </select>
                </div>
              </div>

              <div className="mt-4 flex flex-wrap items-center justify-between gap-3 border-t border-neutral-100 pt-4">
                <div className="inline-flex rounded-full bg-neutral-100 p-1">
                  {modeOptions.map((m) => (
                    <button
                      key={m.value}
                      type="button"
                      onClick={() => setMode(m.value)}
                      className={`cursor-pointer rounded-full px-3 py-1 text-xs font-medium transition ${
                        mode === m.value
                          ? 'bg-white text-[#030712] shadow-xs'
                          : 'text-neutral-500 hover:text-[#030712]'
                      }`}
                    >
                      {m.label}
                    </button>
                  ))}
                </div>

                <label className="flex cursor-pointer items-center gap-2 text-xs font-medium text-neutral-600">
                  <span>Auto-Speak</span>
                  <button
                    type="button"
                    role="switch"
                    aria-checked={autoSpeak}
                    onClick={() => setAutoSpeak((v) => !v)}
                    className={`relative h-5 w-9 rounded-full transition-colors ${
                      autoSpeak ? 'bg-[#030712]' : 'bg-neutral-300'
                    }`}
                  >
                    <span
                      className={`block h-4 w-4 rounded-full bg-white shadow-xs transition-transform ${
                        autoSpeak ? 'translate-x-4.5' : 'translate-x-0.5'
                      }`}
                    />
                  </button>
                </label>
              </div>
            </div>

            {/* Card 2: Recognition, Sign Composer & Collapsible Tuning */}
            <div className="rounded-2xl border border-neutral-200 bg-white p-5">
              <div className="flex items-center justify-between">
                <span className="text-xs font-medium text-neutral-500">Live Recognition</span>
                <span className="font-mono-tabular text-xs text-neutral-400">
                  {Math.round(progress * 100)}% dwell
                </span>
              </div>
              <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-neutral-100">
                <div
                  className="h-full rounded-full bg-[#030712] transition-all duration-75"
                  style={{ width: `${Math.round(progress * 100)}%` }}
                />
              </div>

              <div className="mt-3 space-y-1.5">
                {[0, 1, 2].map((idx) => {
                  const item = topK[idx];
                  const pct = item ? Math.round(item.prob * 100) : 0;
                  return (
                    <div key={idx} className="flex items-center gap-2.5 text-xs">
                      <span className="w-24 truncate font-medium text-neutral-700">
                        {item ? item.localized : '—'}
                      </span>
                      <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-neutral-100">
                        <div
                          className="h-full rounded-full bg-blue-600"
                          style={{ width: `${pct}%` }}
                        />
                      </div>
                      <span className="font-mono-tabular w-8 text-right text-neutral-500">
                        {pct}%
                      </span>
                    </div>
                  );
                })}
              </div>

              {/* Quick Sign Test & Sentence Controls */}
              <div className="mt-5 border-t border-neutral-100 pt-4">
                <div className="mb-2 flex items-center justify-between">
                  <span className="text-xs font-medium text-neutral-500">
                    Quick Sign-to-Voice Test
                  </span>
                  <div className="flex items-center gap-1">
                    <button
                      type="button"
                      title="Space"
                      onClick={() =>
                        setCanonicalText((p) => (p && !p.endsWith(' ') ? `${p} ` : p))
                      }
                      className="inline-flex h-7 cursor-pointer items-center gap-1 rounded-md border border-neutral-200 px-2 text-[11px] font-medium text-neutral-600 hover:bg-neutral-50"
                    >
                      <Space className="h-3 w-3" />
                    </button>
                    <button
                      type="button"
                      title="Backspace"
                      onClick={() => setCanonicalText((p) => p.slice(0, -1))}
                      className="inline-flex h-7 cursor-pointer items-center gap-1 rounded-md border border-neutral-200 px-2 text-[11px] font-medium text-neutral-600 hover:bg-neutral-50"
                    >
                      <Delete className="h-3 w-3" />
                    </button>
                    <button
                      type="button"
                      title="Clear"
                      onClick={() => {
                        setCanonicalText('');
                        setTranslatedText('');
                      }}
                      className="inline-flex h-7 cursor-pointer items-center gap-1 rounded-md border border-neutral-200 px-2 text-[11px] font-medium text-neutral-600 hover:bg-neutral-50"
                    >
                      <RotateCcw className="h-3 w-3" />
                    </button>
                  </div>
                </div>

                <div className="flex flex-wrap gap-1.5">
                  {QUICK_SIGNS.map((s) => (
                    <button
                      key={s.raw}
                      type="button"
                      onClick={() => commitToken(s.raw, true)}
                      className="cursor-pointer rounded-full border border-neutral-200 bg-neutral-50 px-3 py-1 text-xs font-medium text-neutral-700 transition hover:border-neutral-400 hover:bg-white"
                    >
                      {s.label}
                    </button>
                  ))}
                </div>

                <div className="mt-3 flex gap-2">
                  <input
                    type="text"
                    value={customSignInput}
                    onChange={(e) => setCustomSignInput(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter') handleAddCustomSign();
                    }}
                    placeholder="Type any word (e.g. WATER, PLEASE)..."
                    className="h-9 flex-1 rounded-full border border-neutral-200 bg-neutral-50/70 px-3.5 text-xs text-[#030712] placeholder:text-neutral-400 outline-none focus:border-[#030712]"
                  />
                  <button
                    type="button"
                    onClick={handleAddCustomSign}
                    className="h-9 cursor-pointer rounded-full border border-neutral-200 bg-white px-4 text-xs font-medium text-[#030712] hover:bg-neutral-50"
                  >
                    Add
                  </button>
                </div>
              </div>

              {/* Clean Collapsible Tuning */}
              <details className="group mt-4 border-t border-neutral-100 pt-3">
                <summary className="flex cursor-pointer list-none items-center justify-between text-xs font-medium text-neutral-500 hover:text-[#030712]">
                  <span>Detection &amp; Voice Tuning</span>
                  <ChevronDown className="h-3.5 w-3.5 transition-transform group-open:rotate-180" />
                </summary>
                <div className="mt-3 space-y-2.5 text-xs">
                  <div className="flex items-center justify-between gap-3">
                    <span className="text-neutral-500">Confidence</span>
                    <input
                      type="range"
                      min={0.4}
                      max={0.95}
                      step={0.05}
                      value={confTh}
                      onChange={(e) => setConfTh(parseFloat(e.target.value))}
                      className="w-32 accent-[#030712]"
                    />
                    <span className="font-mono-tabular w-10 text-right font-medium text-[#030712]">
                      {Math.round(confTh * 100)}%
                    </span>
                  </div>
                  <div className="flex items-center justify-between gap-3">
                    <span className="text-neutral-500">Dwell Hold</span>
                    <input
                      type="range"
                      min={0.3}
                      max={1.5}
                      step={0.1}
                      value={dwellS}
                      onChange={(e) => setDwellS(parseFloat(e.target.value))}
                      className="w-32 accent-[#030712]"
                    />
                    <span className="font-mono-tabular w-10 text-right font-medium text-[#030712]">
                      {dwellS.toFixed(1)}s
                    </span>
                  </div>
                  <div className="flex items-center justify-between gap-3">
                    <span className="text-neutral-500">Voice Speed</span>
                    <input
                      type="range"
                      min={0.8}
                      max={1.3}
                      step={0.05}
                      value={voiceRate}
                      onChange={(e) => setVoiceRate(parseFloat(e.target.value))}
                      className="w-32 accent-[#030712]"
                    />
                    <span className="font-mono-tabular w-10 text-right font-medium text-[#030712]">
                      {voiceRate.toFixed(2)}x
                    </span>
                  </div>
                </div>
              </details>
            </div>
          </div>
        </div>
      )}

      {/* ── EVALUATION TAB ───────────────────────────────────────────────── */}
      {activeTab === 'evaluation' && (
        <div className="space-y-6">
          <div>
            <h1 className="text-2xl font-semibold tracking-tight text-[#030712]">
              Model Evaluation
            </h1>
            <p className="mt-1 text-sm text-neutral-500">
              Saved accuracy metrics, latency benchmarks, training curves, and confusion
              matrices across all trained models.
            </p>
          </div>

          <div className="space-y-5">
            {evaluations.map((ev) => (
              <div
                key={ev.id}
                className="rounded-2xl border border-neutral-200 bg-white p-6"
              >
                <div className="flex flex-wrap items-center justify-between gap-3 border-b border-neutral-200 pb-4">
                  <div>
                    <div className="font-mono-tabular text-xs uppercase tracking-wider text-neutral-400">
                      {ev.kind_label}
                    </div>
                    <h2 className="mt-0.5 text-lg font-semibold text-[#030712]">
                      {ev.sign_lang_name}
                    </h2>
                  </div>
                  <Badge tone="success" size="md">
                    {(ev.test_accuracy * 100).toFixed(2)}% Accuracy
                  </Badge>
                </div>

                <div className="mt-4 grid grid-cols-2 gap-3 sm:grid-cols-4">
                  <div className="rounded-xl bg-neutral-50 p-3.5">
                    <div className="text-xs text-neutral-500">Test Accuracy</div>
                    <div className="font-mono-tabular mt-1 text-xl font-semibold text-[#030712]">
                      {(ev.test_accuracy * 100).toFixed(2)}%
                    </div>
                  </div>
                  <div className="rounded-xl bg-neutral-50 p-3.5">
                    <div className="text-xs text-neutral-500">Classes</div>
                    <div className="font-mono-tabular mt-1 text-xl font-semibold text-[#030712]">
                      {ev.num_classes}
                    </div>
                  </div>
                  <div className="rounded-xl bg-neutral-50 p-3.5">
                    <div className="text-xs text-neutral-500">Test Samples</div>
                    <div className="font-mono-tabular mt-1 text-xl font-semibold text-[#030712]">
                      {ev.test_samples}
                    </div>
                  </div>
                  <div className="rounded-xl bg-neutral-50 p-3.5">
                    <div className="text-xs text-neutral-500">Mean Latency</div>
                    <div className="font-mono-tabular mt-1 text-xl font-semibold text-[#030712]">
                      {ev.mean_inference_ms != null ? `${ev.mean_inference_ms.toFixed(2)} ms` : '—'}
                    </div>
                  </div>
                </div>

                {(ev.curves_url || ev.confusion_url) && (
                  <div className="mt-5 grid grid-cols-1 items-start gap-4 md:grid-cols-2">
                    {ev.curves_url && (
                      <div className="overflow-hidden rounded-xl border border-neutral-200 bg-white p-2">
                        <img
                          src={ev.curves_url}
                          alt={`${ev.short} training curves`}
                          className="w-full rounded-lg object-contain"
                        />
                        <div className="mt-1.5 text-center text-xs text-neutral-500">
                          Training Curves
                        </div>
                      </div>
                    )}
                    {ev.confusion_url && (
                      <div className="overflow-hidden rounded-xl border border-neutral-200 bg-white p-2">
                        <img
                          src={ev.confusion_url}
                          alt={`${ev.short} confusion matrix`}
                          className="w-full rounded-lg object-contain"
                        />
                        <div className="mt-1.5 text-center text-xs text-neutral-500">
                          Confusion Matrix
                        </div>
                      </div>
                    )}
                  </div>
                )}
              </div>
            ))}
          </div>
        </div>
      )}

      {/* ── DATASET TAB ──────────────────────────────────────────────────── */}
      {activeTab === 'dataset' && (
        <div className="space-y-6">
          <div>
            <h1 className="text-2xl font-semibold tracking-tight text-[#030712]">
              Dataset Distribution
            </h1>
            <p className="mt-1 text-sm text-neutral-500">
              Per-class sample counts across static and dynamic sign vocabularies.
            </p>
          </div>

          <div className="space-y-5">
            {datasets.map((ds) => {
              const maxCount = Math.max(...ds.counts.map((c) => c.count), 1);
              return (
                <div
                  key={ds.id}
                  className="rounded-2xl border border-neutral-200 bg-white p-6"
                >
                  <div className="flex flex-wrap items-center justify-between gap-3 border-b border-neutral-200 pb-4">
                    <div>
                      <div className="font-mono-tabular text-xs uppercase tracking-wider text-neutral-400">
                        {ds.source === 'local_npy' ? 'Local .npy recordings' : 'Evaluated test split'}
                      </div>
                      <h2 className="mt-0.5 text-lg font-semibold text-[#030712]">
                        {ds.title}
                      </h2>
                    </div>
                    <div className="flex gap-2">
                      <Badge tone="neutral" size="md">
                        {ds.num_classes} classes
                      </Badge>
                      <Badge tone="info" size="md">
                        {ds.total_samples} samples
                      </Badge>
                    </div>
                  </div>

                  <div className="mt-4 grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-3">
                    {ds.counts.map((item) => (
                      <div
                        key={item.label}
                        className="flex items-center gap-2.5 rounded-lg bg-neutral-50 px-3 py-2"
                      >
                        <span className="w-24 truncate font-mono-tabular text-xs font-medium text-[#030712]">
                          {item.label}
                        </span>
                        <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-neutral-200">
                          <div
                            className="h-full rounded-full bg-[#030712]"
                            style={{ width: `${Math.round((item.count / maxCount) * 100)}%` }}
                          />
                        </div>
                        <span className="font-mono-tabular w-8 text-right text-xs text-neutral-500">
                          {item.count}
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}
    </main>
  );
}
