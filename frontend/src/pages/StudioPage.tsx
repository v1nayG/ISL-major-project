import { useCallback, useEffect, useRef, useState } from 'react';
import {
  Camera,
  Check,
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
import { Button } from '../components/ui/button';
import { Card } from '../components/ui/card';
import { EmptyState } from '../components/ui/empty-state';
import { SegmentedControl } from '../components/ui/segmented-control';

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
  'HELLO',
  'THANK_YOU',
  'GOOD_MORNING',
  'HOW_ARE_YOU',
  'GOOD_AFTERNOON',
  'GOOD_EVENING',
  'GOOD_NIGHT',
  'ALRIGHT',
  'PLEASED',
  'HELP',
  'WATER',
  'PLEASE',
  'SORRY',
];

/**
 * Main translator workspace combining:
 * - 21st.dev System Prompt Editor (@aadixc0de) stage card with top/bottom hairline bars
 * - 21st.dev Outline Inspector Panel (@aloksivastava1025) uniform control rows
 * - affectUI Clean EmptyState, Button, Badge, Card primitives
 */
export function StudioPage({ overview, activeTab, onTabChange }: StudioPageProps) {
  // Configuration state
  const [signLang, setSignLang] = useState<string>('isl');
  const [outputLang, setOutputLang] = useState<string>('hi');
  const [mode, setMode] = useState<string>('auto');
  const [autoSpeak, setAutoSpeak] = useState<boolean>(true);
  const [webFallback, setWebFallback] = useState<boolean>(true);
  const [confTh, setConfTh] = useState<number>(overview?.conf_threshold ?? 0.75);
  const [dwellS, setDwellS] = useState<number>(overview?.dwell_seconds ?? 0.8);
  const [voiceRate, setVoiceRate] = useState<number>(1.0);

  // Transcript & translation state
  const [canonicalText, setCanonicalText] = useState<string>('');
  const [translatedText, setTranslatedText] = useState<string>('');
  const [customSignInput, setCustomSignInput] = useState<string>('');
  const [copied, setCopied] = useState<boolean>(false);

  // Camera & WebSocket recognition state
  const [camRunning, setCamRunning] = useState<boolean>(false);
  const [camError, setCamError] = useState<string | null>(null);
  const [fps, setFps] = useState<number>(0);
  const [handCount, setHandCount] = useState<number>(0);
  const [liveStatus, setLiveStatus] = useState<string>('Idle');
  const [progress, setProgress] = useState<number>(0);
  const [topK, setTopK] = useState<TopPrediction[]>([]);

  // Evaluation & Dataset tabs state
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

  // Sync evaluations / datasets when switching tabs
  useEffect(() => {
    if (activeTab === 'evaluation' && evaluations.length === 0) {
      fetchEvaluations().then(setEvaluations).catch(() => {});
    }
    if (activeTab === 'dataset' && datasets.length === 0) {
      fetchDatasets().then(setDatasets).catch(() => {});
    }
  }, [activeTab, evaluations.length, datasets.length]);

  // Live re-translate canonical tokens whenever text or outputLang changes
  useEffect(() => {
    if (!canonicalText.trim()) {
      setTranslatedText('');
      return;
    }
    let cancelled = false;
    translateText(canonicalText, outputLang, webFallback).then((res) => {
      if (!cancelled) setTranslatedText(res.translated);
    });
    return () => {
      cancelled = true;
    };
  }, [canonicalText, outputLang, webFallback]);

  const commitToken = useCallback(
    async (rawToken: string, isWord = true) => {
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
        const res = await translateText(cleaned, cfg.outputLang, webFallback);
        if (res.translated) {
          await speakText(res.translated, cfg.outputLang, cfg.voiceRate);
        }
      }
    },
    [webFallback],
  );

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

      // Connect WebSocket for backend MediaPipe + TF inference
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
          // Ignore malformed frame packets
        }
      };

      // Attach video stream and start frame loop once element mounts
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
    modeOptions.push({ value: 'auto', label: 'Words + Letters' });
  }
  if (curSpec?.has_static) {
    modeOptions.push({ value: 'static', label: 'Letters / Static' });
  }
  if (curSpec?.has_dynamic) {
    modeOptions.push({ value: 'dynamic', label: 'Words / Dynamic' });
  }
  if (modeOptions.length === 0) {
    modeOptions.push({ value: 'track', label: 'Tracking Only' });
  }

  const mlAvailable = overview?.ml_available ?? false;

  return (
    <main className="mx-auto w-full max-w-6xl px-4 py-6 sm:px-6">
      {/* Mobile tab switcher */}
      <div className="mb-4 sm:hidden">
        <SegmentedControl<StudioTab>
          variant="tray"
          fullWidth
          size="sm"
          kind="tabs"
          value={activeTab}
          onChange={onTabChange}
          options={[
            { value: 'live', label: 'Live Studio' },
            { value: 'evaluation', label: 'Evaluation' },
            { value: 'dataset', label: 'Dataset' },
          ]}
        />
      </div>

      {/* ── LIVE STUDIO TAB ──────────────────────────────────────────────── */}
      {activeTab === 'live' && (
        <div className="grid grid-cols-1 gap-5 lg:grid-cols-[1fr_376px] lg:items-start">
          {/* Left: System Prompt Editor-inspired Camera & Translated Output Stage */}
          <div className="overflow-hidden rounded-xl border border-neutral-200 bg-white shadow-[0_1px_2px_rgba(0,0,0,0.04)]">
            {/* Top card toolbar (h-12) */}
            <div className="flex h-12 items-center justify-between border-b border-neutral-200 px-4">
              <div className="flex items-center gap-2.5">
                <span className="text-sm font-medium text-neutral-900">Camera Stage</span>
                <Badge
                  tone={camRunning ? 'success' : 'neutral'}
                  size="sm"
                  dot={!camRunning}
                  live={camRunning}
                >
                  {camRunning ? 'Live' : 'Idle'}
                </Badge>
                {!mlAvailable && (
                  <Badge tone="warning" size="sm">
                    UI Preview Mode
                  </Badge>
                )}
              </div>

              <div className="flex items-center gap-3">
                <span className="font-mono-tabular hidden text-xs text-neutral-500 sm:inline">
                  {fps > 0 ? `${fps.toFixed(1)} FPS` : '— FPS'} · Hands: {handCount}
                </span>
                {camRunning ? (
                  <Button
                    variant="destructive"
                    size="sm"
                    icon={<Square className="h-3 w-3" />}
                    onClick={stopCamera}
                  >
                    Stop
                  </Button>
                ) : (
                  <Button
                    variant="primary"
                    size="sm"
                    icon={<Play className="h-3 w-3" />}
                    onClick={startCamera}
                  >
                    Start Camera
                  </Button>
                )}
              </div>
            </div>

            {/* 4:3 Webcam / EmptyState Viewport */}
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
                  <div className="absolute right-3 bottom-3 left-3 flex items-center justify-between gap-2 rounded-lg border border-neutral-200/90 bg-white/95 px-3 py-2 backdrop-blur-sm">
                    <span className="truncate text-xs font-medium text-neutral-800">
                      {liveStatus}
                    </span>
                    <span className="font-mono-tabular shrink-0 text-[11px] text-neutral-500">
                      {Math.round(progress * 100)}% dwell
                    </span>
                  </div>
                </>
              ) : (
                <div className="flex h-full w-full items-center justify-center p-6">
                  <EmptyState
                    bare
                    icon={<Camera className="h-4 w-4" />}
                    title={camError ? 'Camera access unavailable' : 'Camera inactive'}
                    text={
                      camError ||
                      'Start your webcam for live hand tracking, or click any sign chip in the inspector to test translation & speech.'
                    }
                    action={
                      <Button
                        variant="secondary"
                        size="md"
                        icon={<Camera className="h-3.5 w-3.5" />}
                        onClick={startCamera}
                      >
                        Start Camera
                      </Button>
                    }
                  />
                </div>
              )}
            </div>

            {/* Bottom attached live translated voice output strip */}
            <div className="flex flex-col justify-between gap-3 border-t border-neutral-200 bg-neutral-50/70 px-4 py-3 sm:flex-row sm:items-center">
              <div className="min-w-0 flex-1">
                <div className="flex items-center gap-2 text-[11px] font-medium uppercase tracking-wider text-neutral-500">
                  <span>Translated Output</span>
                  <span className="font-mono-tabular text-neutral-400">·</span>
                  <span>
                    {outputLanguages.find((l) => l.code === outputLang)?.name ?? outputLang}
                  </span>
                </div>
                <div className="mt-0.5 truncate text-lg font-semibold text-neutral-950">
                  {translatedText || (
                    <span className="text-sm font-normal text-neutral-400">
                      Recognized signs will translate and speak here...
                    </span>
                  )}
                </div>
              </div>

              <div className="flex shrink-0 items-center gap-2">
                <Button
                  variant="secondary"
                  size="sm"
                  icon={copied ? <Check className="h-3.5 w-3.5" /> : <Copy className="h-3.5 w-3.5" />}
                  onClick={handleCopy}
                  disabled={!translatedText && !canonicalText}
                >
                  {copied ? 'Copied' : 'Copy'}
                </Button>
                <Button
                  variant="primary"
                  size="sm"
                  icon={<Volume2 className="h-3.5 w-3.5" />}
                  onClick={handleSpeakSentence}
                  disabled={!translatedText && !canonicalText}
                >
                  Speak
                </Button>
              </div>
            </div>
          </div>

          {/* Right: 21st.dev Outline Inspector Panel (@aloksivastava1025) */}
          <aside className="rounded-2xl border border-[#e4e4e6] bg-[#fbfbfb] p-3.5 shadow-[0_12px_32px_-24px_rgba(0,0,0,0.18)]">
            {/* Section 1: Configuration */}
            <div className="mb-4">
              <div className="mx-1.5 mb-2 text-[11px] font-medium uppercase tracking-[0.05em] text-[#77777c]">
                Configuration
              </div>
              <div className="flex flex-col gap-2">
                <label className="flex h-[36px] items-center justify-between gap-2 rounded-[9px] bg-[#f2f2f3] px-3 shadow-[inset_0_0_0_1px_#e9e9eb]">
                  <span className="text-[13px] text-[#52525b]">Sign From</span>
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
                    className="max-w-[190px] bg-transparent text-right text-[13px] font-medium text-[#18181b] outline-none"
                  >
                    {signLanguages.map((s) => (
                      <option key={s.key} value={s.key}>
                        {s.short}
                      </option>
                    ))}
                  </select>
                </label>

                <label className="flex h-[36px] items-center justify-between gap-2 rounded-[9px] bg-[#f2f2f3] px-3 shadow-[inset_0_0_0_1px_#e9e9eb]">
                  <span className="text-[13px] text-[#52525b]">Voice Language</span>
                  <select
                    value={outputLang}
                    onChange={(e) => setOutputLang(e.target.value)}
                    className="max-w-[190px] bg-transparent text-right text-[13px] font-medium text-[#18181b] outline-none"
                  >
                    {outputLanguages.map((l) => (
                      <option key={l.code} value={l.code}>
                        {l.name}
                      </option>
                    ))}
                  </select>
                </label>

                <label className="flex h-[36px] items-center justify-between gap-2 rounded-[9px] bg-[#f2f2f3] px-3 shadow-[inset_0_0_0_1px_#e9e9eb]">
                  <span className="text-[13px] text-[#52525b]">Mode</span>
                  <select
                    value={mode}
                    onChange={(e) => setMode(e.target.value)}
                    className="max-w-[190px] bg-transparent text-right text-[13px] font-medium text-[#18181b] outline-none"
                  >
                    {modeOptions.map((m) => (
                      <option key={m.value} value={m.value}>
                        {m.label}
                      </option>
                    ))}
                  </select>
                </label>

                <div className="flex h-[36px] items-center justify-between rounded-[9px] bg-[#f2f2f3] px-3 shadow-[inset_0_0_0_1px_#e9e9eb]">
                  <span className="text-[13px] text-[#52525b]">Auto-Speak Signs</span>
                  <button
                    type="button"
                    role="switch"
                    aria-checked={autoSpeak}
                    onClick={() => setAutoSpeak((v) => !v)}
                    className={`relative h-5 w-9 rounded-full transition-colors ${
                      autoSpeak ? 'bg-neutral-900' : 'bg-neutral-300'
                    }`}
                  >
                    <span
                      className={`block h-4 w-4 rounded-full bg-white shadow-xs transition-transform ${
                        autoSpeak ? 'translate-x-4.5' : 'translate-x-0.5'
                      }`}
                    />
                  </button>
                </div>

                <div className="flex h-[36px] items-center justify-between rounded-[9px] bg-[#f2f2f3] px-3 shadow-[inset_0_0_0_1px_#e9e9eb]">
                  <span className="text-[13px] text-[#52525b]">Smart Phrase Translation</span>
                  <button
                    type="button"
                    role="switch"
                    aria-checked={webFallback}
                    onClick={() => setWebFallback((v) => !v)}
                    className={`relative h-5 w-9 rounded-full transition-colors ${
                      webFallback ? 'bg-neutral-900' : 'bg-neutral-300'
                    }`}
                  >
                    <span
                      className={`block h-4 w-4 rounded-full bg-white shadow-xs transition-transform ${
                        webFallback ? 'translate-x-4.5' : 'translate-x-0.5'
                      }`}
                    />
                  </button>
                </div>
              </div>
            </div>

            {/* Section 2: Transcript & Quick Sign Composer */}
            <div className="mb-4 border-t border-[#e9e9eb] pt-3.5">
              <div className="mx-1.5 mb-2 flex items-center justify-between">
                <span className="text-[11px] font-medium uppercase tracking-[0.05em] text-[#77777c]">
                  Transcript &amp; Composer
                </span>
                <span className="font-mono-tabular text-[11px] text-[#8b8b90]">
                  {canonicalText.trim() ? `${canonicalText.trim().split(/\s+/).length} tokens` : 'empty'}
                </span>
              </div>

              <div className="rounded-[10px] border border-[#e4e4e6] bg-white p-3">
                <div className="min-h-[54px] text-sm font-medium text-neutral-900 break-words">
                  {canonicalText || (
                    <span className="font-normal text-neutral-400">
                      Sign glosses accumulate here...
                    </span>
                  )}
                </div>
                <div className="mt-2.5 grid grid-cols-4 gap-1.5">
                  <Button
                    variant="secondary"
                    size="sm"
                    icon={<Space className="h-3 w-3" />}
                    onClick={() =>
                      setCanonicalText((p) => (p && !p.endsWith(' ') ? `${p} ` : p))
                    }
                  >
                    Space
                  </Button>
                  <Button
                    variant="secondary"
                    size="sm"
                    icon={<Delete className="h-3 w-3" />}
                    onClick={() => setCanonicalText((p) => p.slice(0, -1))}
                  >
                    Del
                  </Button>
                  <Button
                    variant="secondary"
                    size="sm"
                    icon={<RotateCcw className="h-3 w-3" />}
                    onClick={() => {
                      setCanonicalText('');
                      setTranslatedText('');
                    }}
                  >
                    Clear
                  </Button>
                  <Button
                    variant="primary"
                    size="sm"
                    icon={<Volume2 className="h-3 w-3" />}
                    onClick={handleSpeakSentence}
                  >
                    Speak
                  </Button>
                </div>
              </div>

              {/* Quick sign chips + finger-spelled input */}
              <div className="mt-2.5 rounded-[10px] border border-[#e4e4e6] bg-white p-2.5">
                <div className="mb-1.5 text-[11px] font-medium text-neutral-500">
                  Quick Sign &amp; Voice Test
                </div>
                <div className="flex flex-wrap gap-1">
                  {QUICK_SIGNS.map((s) => (
                    <button
                      key={s}
                      type="button"
                      onClick={() => commitToken(s, true)}
                      className="rounded border border-neutral-200 bg-neutral-50 px-2 py-0.5 font-mono-tabular text-[11px] font-medium text-neutral-700 transition-colors hover:border-neutral-400 hover:bg-neutral-100"
                    >
                      {s.replace(/_/g, ' ')}
                    </button>
                  ))}
                </div>
                <div className="mt-2 flex gap-1.5">
                  <input
                    type="text"
                    value={customSignInput}
                    onChange={(e) => setCustomSignInput(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter') handleAddCustomSign();
                    }}
                    placeholder="Type a sign word (e.g. WATER)..."
                    className="h-7 flex-1 rounded-md border border-neutral-200 bg-white px-2.5 text-xs text-neutral-900 placeholder:text-neutral-400 outline-none focus:border-neutral-900"
                  />
                  <Button variant="secondary" size="sm" onClick={handleAddCustomSign}>
                    Add
                  </Button>
                </div>
              </div>
            </div>

            {/* Section 3: Recognition & Dwell */}
            <div className="mb-4 border-t border-[#e9e9eb] pt-3.5">
              <div className="mx-1.5 mb-2 flex items-center justify-between">
                <span className="text-[11px] font-medium uppercase tracking-[0.05em] text-[#77777c]">
                  Recognition &amp; Dwell
                </span>
                <span className="font-mono-tabular text-[11px] text-[#2b2b2e]">
                  {Math.round(progress * 100)}%
                </span>
              </div>
              <div className="mb-2.5 h-1.5 w-full overflow-hidden rounded-full bg-[#e4e4e7]">
                <div
                  className="h-full bg-neutral-900 transition-all duration-75"
                  style={{ width: `${Math.round(progress * 100)}%` }}
                />
              </div>
              <div className="space-y-1.5">
                {[0, 1, 2].map((idx) => {
                  const item = topK[idx];
                  const pct = item ? Math.round(item.prob * 100) : 0;
                  return (
                    <div
                      key={idx}
                      className="flex h-[30px] items-center gap-2 rounded-[8px] bg-[#f2f2f3] px-2.5 text-xs shadow-[inset_0_0_0_1px_#e9e9eb]"
                    >
                      <span className="w-24 truncate font-medium text-neutral-800">
                        {item ? item.localized : '—'}
                      </span>
                      <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-white">
                        <div
                          className="h-full rounded-full bg-blue-600"
                          style={{ width: `${pct}%` }}
                        />
                      </div>
                      <span className="font-mono-tabular w-9 text-right text-[11px] text-neutral-600">
                        {pct}%
                      </span>
                    </div>
                  );
                })}
              </div>
            </div>

            {/* Section 4: Detection Tuning */}
            <div className="border-t border-[#e9e9eb] pt-3.5">
              <div className="mx-1.5 mb-2 text-[11px] font-medium uppercase tracking-[0.05em] text-[#77777c]">
                Detection Tuning
              </div>
              <div className="flex flex-col gap-2">
                <div className="flex h-[34px] items-center justify-between gap-3 rounded-[9px] bg-[#f2f2f3] px-3 shadow-[inset_0_0_0_1px_#e9e9eb]">
                  <span className="text-[12px] text-[#52525b]">Confidence</span>
                  <input
                    type="range"
                    min={0.4}
                    max={0.95}
                    step={0.05}
                    value={confTh}
                    onChange={(e) => setConfTh(parseFloat(e.target.value))}
                    className="w-28 accent-neutral-900"
                  />
                  <span className="font-mono-tabular w-10 text-right text-[12px] font-medium text-[#2b2b2e]">
                    {Math.round(confTh * 100)}%
                  </span>
                </div>

                <div className="flex h-[34px] items-center justify-between gap-3 rounded-[9px] bg-[#f2f2f3] px-3 shadow-[inset_0_0_0_1px_#e9e9eb]">
                  <span className="text-[12px] text-[#52525b]">Dwell Hold</span>
                  <input
                    type="range"
                    min={0.3}
                    max={1.5}
                    step={0.1}
                    value={dwellS}
                    onChange={(e) => setDwellS(parseFloat(e.target.value))}
                    className="w-28 accent-neutral-900"
                  />
                  <span className="font-mono-tabular w-10 text-right text-[12px] font-medium text-[#2b2b2e]">
                    {dwellS.toFixed(1)}s
                  </span>
                </div>

                <div className="flex h-[34px] items-center justify-between gap-3 rounded-[9px] bg-[#f2f2f3] px-3 shadow-[inset_0_0_0_1px_#e9e9eb]">
                  <span className="text-[12px] text-[#52525b]">Voice Speed</span>
                  <input
                    type="range"
                    min={0.8}
                    max={1.3}
                    step={0.05}
                    value={voiceRate}
                    onChange={(e) => setVoiceRate(parseFloat(e.target.value))}
                    className="w-28 accent-neutral-900"
                  />
                  <span className="font-mono-tabular w-10 text-right text-[12px] font-medium text-[#2b2b2e]">
                    {voiceRate.toFixed(2)}x
                  </span>
                </div>
              </div>
            </div>
          </aside>
        </div>
      )}

      {/* ── EVALUATION TAB ───────────────────────────────────────────────── */}
      {activeTab === 'evaluation' && (
        <div className="space-y-6">
          <div>
            <h1 className="text-2xl font-semibold tracking-tight text-neutral-950">
              Model Evaluation
            </h1>
            <p className="mt-1 text-sm text-neutral-500">
              Saved accuracy metrics, latency benchmarks, training curves, and confusion
              matrices across all trained models.
            </p>
          </div>

          <div className="space-y-5">
            {evaluations.map((ev) => (
              <Card key={ev.id} className="p-6">
                <div className="flex flex-wrap items-center justify-between gap-3 border-b border-neutral-200 pb-4">
                  <div>
                    <div className="font-mono-tabular text-xs uppercase tracking-wider text-neutral-500">
                      {ev.kind_label}
                    </div>
                    <h2 className="mt-0.5 text-lg font-semibold text-neutral-950">
                      {ev.sign_lang_name}
                    </h2>
                  </div>
                  <Badge tone="success" size="md">
                    {(ev.test_accuracy * 100).toFixed(2)}% Accuracy
                  </Badge>
                </div>

                <div className="mt-4 grid grid-cols-2 gap-3 sm:grid-cols-4">
                  <div className="rounded-lg border border-neutral-200 bg-neutral-50/70 p-3">
                    <div className="text-xs text-neutral-500">Test Accuracy</div>
                    <div className="font-mono-tabular mt-1 text-xl font-semibold text-neutral-950">
                      {(ev.test_accuracy * 100).toFixed(2)}%
                    </div>
                  </div>
                  <div className="rounded-lg border border-neutral-200 bg-neutral-50/70 p-3">
                    <div className="text-xs text-neutral-500">Classes</div>
                    <div className="font-mono-tabular mt-1 text-xl font-semibold text-neutral-950">
                      {ev.num_classes}
                    </div>
                  </div>
                  <div className="rounded-lg border border-neutral-200 bg-neutral-50/70 p-3">
                    <div className="text-xs text-neutral-500">Test Samples</div>
                    <div className="font-mono-tabular mt-1 text-xl font-semibold text-neutral-950">
                      {ev.test_samples}
                    </div>
                  </div>
                  <div className="rounded-lg border border-neutral-200 bg-neutral-50/70 p-3">
                    <div className="text-xs text-neutral-500">Mean Latency</div>
                    <div className="font-mono-tabular mt-1 text-xl font-semibold text-neutral-950">
                      {ev.mean_inference_ms != null ? `${ev.mean_inference_ms.toFixed(2)} ms` : '—'}
                    </div>
                  </div>
                </div>

                {(ev.curves_url || ev.confusion_url) && (
                  <div className="mt-5 grid grid-cols-1 items-start gap-4 md:grid-cols-2">
                    {ev.curves_url && (
                      <div className="overflow-hidden rounded-lg border border-neutral-200 bg-white p-2">
                        <img
                          src={ev.curves_url}
                          alt={`${ev.short} training curves`}
                          className="w-full rounded object-contain"
                        />
                        <div className="mt-1.5 text-center text-xs text-neutral-500">
                          Training Curves
                        </div>
                      </div>
                    )}
                    {ev.confusion_url && (
                      <div className="overflow-hidden rounded-lg border border-neutral-200 bg-white p-2">
                        <img
                          src={ev.confusion_url}
                          alt={`${ev.short} confusion matrix`}
                          className="w-full rounded object-contain"
                        />
                        <div className="mt-1.5 text-center text-xs text-neutral-500">
                          Confusion Matrix
                        </div>
                      </div>
                    )}
                  </div>
                )}
              </Card>
            ))}
          </div>
        </div>
      )}

      {/* ── DATASET TAB ──────────────────────────────────────────────────── */}
      {activeTab === 'dataset' && (
        <div className="space-y-6">
          <div>
            <h1 className="text-2xl font-semibold tracking-tight text-neutral-950">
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
                <Card key={ds.id} className="p-6">
                  <div className="flex flex-wrap items-center justify-between gap-3 border-b border-neutral-200 pb-4">
                    <div>
                      <div className="font-mono-tabular text-xs uppercase tracking-wider text-neutral-500">
                        {ds.source === 'local_npy' ? 'Local .npy recordings' : 'Evaluated test split'}
                      </div>
                      <h2 className="mt-0.5 text-lg font-semibold text-neutral-950">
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
                        className="flex items-center gap-2.5 rounded-md border border-neutral-200 bg-neutral-50/60 px-3 py-1.5"
                      >
                        <span className="w-24 truncate font-mono-tabular text-xs font-medium text-neutral-800">
                          {item.label}
                        </span>
                        <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-neutral-200">
                          <div
                            className="h-full rounded-full bg-neutral-900"
                            style={{ width: `${Math.round((item.count / maxCount) * 100)}%` }}
                          />
                        </div>
                        <span className="font-mono-tabular w-8 text-right text-xs text-neutral-600">
                          {item.count}
                        </span>
                      </div>
                    ))}
                  </div>
                </Card>
              );
            })}
          </div>
        </div>
      )}
    </main>
  );
}
