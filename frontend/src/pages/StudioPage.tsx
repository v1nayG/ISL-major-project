import { useCallback, useEffect, useRef, useState } from 'react';
import {
  ArrowRight,
  ArrowUpRight,
  BookOpen,
  Camera,
  Check,
  ChevronDown,
  Copy,
  Delete,
  RotateCcw,
  SlidersHorizontal,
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
import { DatasetView } from '../components/studio/DatasetView';
import { EvaluationView } from '../components/studio/EvaluationView';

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

const EASY_WORD_GUIDE: { word: string; cue: string }[] = [
  { word: 'HELLO', cue: 'Open palm (5 spread)' },
  { word: 'THANK_YOU', cue: 'Peace sign (V)' },
  { word: 'GOOD', cue: 'Thumbs UP' },
  { word: 'BAD', cue: 'Thumbs DOWN' },
  { word: 'OK', cue: 'L-shape (thumb + index)' },
  { word: 'ALRIGHT', cue: 'OK circle + 3 up' },
  { word: 'PLEASE', cue: '1 finger up (index)' },
  { word: 'COME_HERE', cue: '4 fingers wave, thumb still' },
  { word: 'HELP', cue: 'ILY (thumb+index+pinky)' },
  { word: 'WATER', cue: 'Call me (thumb+pinky)' },
  { word: 'FOOD', cue: '3 fingers up' },
  { word: 'SORRY', cue: '4 fingers (thumb in)' },
  { word: 'HAPPY', cue: 'Rock-on (index+pinky)' },
  { word: 'YES', cue: 'Pinky finger up only' },
  { word: 'STOP', cue: 'Closed fist' },
  { word: 'PLEASED', cue: 'Both palms (Namaste)' },
  { word: 'NO', cue: 'Both fists together' },
  { word: 'WAIT', cue: 'Both hands Peace (V)' },
  { word: 'HOME', cue: 'Both hands roof (^)' },
];

const DEFAULT_WORDS = EASY_WORD_GUIDE.map((item) => item.word);

const ISL_LETTER_HINTS: Record<string, { hands: '1H' | '2H'; cue: string; warn?: string }> = {
  A: { hands: '2H', cue: '2 fists, thumbs tent (/\\)' },
  B: { hands: '2H', cue: '2 curved half-rings (OO)' },
  C: { hands: '1H', cue: 'Sideways C curve' },
  D: { hands: '2H', cue: 'Index up + C curve' },
  E: { hands: '2H', cue: 'C curve + index in middle' },
  F: { hands: '2H', cue: 'Cross 2 fingers over 2' },
  G: { hands: '2H', cue: '2 fists stacked vertically' },
  H: { hands: '1H', cue: '1 vertical flat palm' },
  I: { hands: '1H', cue: 'Index up (not pinky!)' },
  J: { hands: '2H', cue: 'Side L + index touch', warn: 'Flips on mirror' },
  K: { hands: '2H', cue: 'Index up + hook on top' },
  L: { hands: '1H', cue: 'Thumb + index L-shape' },
  M: { hands: '2H', cue: 'Flat hand on 3 fingers' },
  N: { hands: '2H', cue: 'Flat hand on 2 fingers' },
  O: { hands: '1H', cue: 'All tips touch into O' },
  P: { hands: '2H', cue: 'Index up + pinch tip' },
  Q: { hands: '1H', cue: '1 pinch / small C' },
  R: { hands: '1H', cue: '1 horizontal flat palm' },
  S: { hands: '1H', cue: '1 curled fist' },
  T: { hands: '2H', cue: '2 index fingers form T' },
  U: { hands: '1H', cue: 'Thumb + pinky up (back)' },
  V: { hands: '1H', cue: 'Peace V (back facing)' },
  W: { hands: '1H', cue: '1 spread palm tilted' },
  X: { hands: '2H', cue: 'Cross both index fingers' },
  Y: { hands: '2H', cue: 'Fork + index into base', warn: 'Model reads C' },
  Z: { hands: '2H', cue: 'Flat up + flat sideways' },
};

const ISL_NUMBER_HINTS: Record<string, { hands: '1H' | '2H'; cue: string }> = {
  '0': { hands: '1H', cue: 'Closed O-ring' },
  '1': { hands: '1H', cue: 'Index up' },
  '2': { hands: '1H', cue: '2 fingers (V)' },
  '3': { hands: '1H', cue: '3 fingers up' },
  '4': { hands: '1H', cue: '4 up, thumb in' },
  '5': { hands: '1H', cue: 'Open palm (5)' },
  '6': { hands: '1H', cue: 'Pinky up only' },
  '7': { hands: '1H', cue: 'Index hook' },
  '8': { hands: '1H', cue: 'Thumb+mid+ring' },
  '9': { hands: '1H', cue: 'Thumb down-left' },
  '10': { hands: '2H', cue: 'Both open palms' },
};

const HAND_CONNECTIONS: [number, number][] = [
  [0, 1], [1, 2], [2, 3], [3, 4],       // Thumb
  [0, 5], [5, 6], [6, 7], [7, 8],       // Index
  [5, 9], [9, 10], [10, 11], [11, 12],  // Middle
  [9, 13], [13, 14], [14, 15], [15, 16],// Ring
  [13, 17], [0, 17], [17, 18], [18, 19], [19, 20], // Pinky & palm
];

function drawHandSkeleton(
  canvas: HTMLCanvasElement | null,
  hands: number[][][],
) {
  if (!canvas) return;
  const w = canvas.clientWidth || 640;
  const h = canvas.clientHeight || 480;
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  ctx.clearRect(0, 0, w, h);
  if (!hands || hands.length === 0) return;

  for (let hi = 0; hi < hands.length; hi++) {
    const pts = hands[hi];
    if (!pts || pts.length < 21) continue;
    const lineColor = hi === 0 ? 'rgba(16, 185, 129, 0.92)' : 'rgba(56, 189, 248, 0.92)';
    const dotColor = hi === 0 ? '#ecfdf5' : '#e0f2fe';

    // Subtle bounding box
    let minX = 1, minY = 1, maxX = 0, maxY = 0;
    for (const [x, y] of pts) {
      if (x < minX) minX = x;
      if (y < minY) minY = y;
      if (x > maxX) maxX = x;
      if (y > maxY) maxY = y;
    }
    const pad = 0.025;
    ctx.strokeStyle = hi === 0 ? 'rgba(16, 185, 129, 0.45)' : 'rgba(56, 189, 248, 0.45)';
    ctx.lineWidth = 1.5;
    ctx.strokeRect(
      Math.max(0, minX - pad) * w,
      Math.max(0, minY - pad) * h,
      Math.min(1, maxX - minX + pad * 2) * w,
      Math.min(1, maxY - minY + pad * 2) * h,
    );

    // Bone connections
    ctx.strokeStyle = lineColor;
    ctx.lineWidth = 2.6;
    ctx.lineCap = 'round';
    ctx.beginPath();
    for (const [a, b] of HAND_CONNECTIONS) {
      ctx.moveTo(pts[a][0] * w, pts[a][1] * h);
      ctx.lineTo(pts[b][0] * w, pts[b][1] * h);
    }
    ctx.stroke();

    // 21 landmark joints
    for (let i = 0; i < pts.length; i++) {
      const [x, y] = pts[i];
      const isTip = i === 4 || i === 8 || i === 12 || i === 16 || i === 20;
      const isWrist = i === 0;
      ctx.beginPath();
      ctx.arc(x * w, y * h, isWrist ? 5.2 : isTip ? 4.4 : 3.2, 0, Math.PI * 2);
      ctx.fillStyle = isWrist ? lineColor : dotColor;
      ctx.fill();
      ctx.lineWidth = 1.4;
      ctx.strokeStyle = '#030712';
      ctx.stroke();
    }
  }
}

function WaveformIcon() {
  return (
    <span className="inline-flex h-4 items-center gap-[2.5px]" aria-hidden="true">
      <span className="sb-wave-bar" style={{ animationDelay: '0ms' }} />
      <span className="sb-wave-bar" style={{ animationDelay: '160ms' }} />
      <span className="sb-wave-bar" style={{ animationDelay: '320ms' }} />
    </span>
  );
}

/**
 * Main Studio Page elevated to match the exact shadcnspace hero-01 + feature-01 design system:
 * - Subtle sky-to-amber blur wash behind the editorial `Live studio` header
 * - Inline language pair & auto-speak toolbar right at eye level
 * - Cinema-framed 4:3 Camera Stage (`rounded-[24px]` outer mat + `rounded-[16px]` viewport)
 * - Right `feature-01` neutral mat holding hero Translated Voice Output, Confidence bars & Sign Pad
 */
export function StudioPage({ overview, activeTab, onTabChange }: StudioPageProps) {
  const [signLang, setSignLang] = useState<string>('isl');
  const [outputLang, setOutputLang] = useState<string>('hi');
  const [mode, setMode] = useState<string>('letters');
  const [autoSpeak, setAutoSpeak] = useState<boolean>(true);
  const [showTuning, setShowTuning] = useState<boolean>(false);
  const [showGuide, setShowGuide] = useState<boolean>(false);
  const [confTh, setConfTh] = useState<number>(overview?.conf_threshold ?? 0.65);
  const [dwellS, setDwellS] = useState<number>(overview?.dwell_seconds ?? 0.45);
  const [voiceRate, setVoiceRate] = useState<number>(1.0);

  const [canonicalText, setCanonicalText] = useState<string>('');
  const [translatedText, setTranslatedText] = useState<string>('');
  const [customSignInput, setCustomSignInput] = useState<string>('');
  const [copied, setCopied] = useState<boolean>(false);
  const [speaking, setSpeaking] = useState<boolean>(false);

  const [camRunning, setCamRunning] = useState<boolean>(false);
  const [camError, setCamError] = useState<string | null>(null);
  const [fps, setFps] = useState<number>(0);
  const [latencyMs, setLatencyMs] = useState<number>(0);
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
  const overlayCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const wsRef = useRef<WebSocket | null>(null);
  const timerRef = useRef<number | null>(null);
  const inFlightRef = useRef<boolean>(false);
  const runningRef = useRef<boolean>(false);
  const rafRef = useRef<number | null>(null);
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

  const playVoice = useCallback(async (text: string, lang: string, rate: number) => {
    const cleaned = text.trim();
    if (!cleaned) return;
    setSpeaking(true);
    try {
      await speakText(cleaned, lang, rate);
    } finally {
      setTimeout(() => setSpeaking(false), 650);
    }
  }, []);

  const commitToken = useCallback(
    async (rawToken: string, isWord = true, preTranslated?: string) => {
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
        if (preTranslated && preTranslated.trim()) {
          void playVoice(preTranslated, cfg.outputLang, cfg.voiceRate);
        } else {
          const res = await translateText(cleaned, cfg.outputLang, true);
          if (res.translated) {
            void playVoice(res.translated, cfg.outputLang, cfg.voiceRate);
          }
        }
      }
    },
    [playVoice],
  );

  const stopCamera = useCallback(() => {
    runningRef.current = false;
    inFlightRef.current = false;
    if (rafRef.current !== null) {
      window.cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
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
    drawHandSkeleton(overlayCanvasRef.current, []);
    setCamRunning(false);
    setLiveStatus('Idle');
    setFps(0);
    setLatencyMs(0);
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
      runningRef.current = true;
      inFlightRef.current = false;
      setCamRunning(true);
      setLiveStatus('Starting camera...');

      const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
      const ws = new WebSocket(`${proto}//${window.location.host}/ws/recognize`);
      wsRef.current = ws;

      const CAPTURE_W = 320;
      const CAPTURE_H = 240;

      const sendNextFrame = () => {
        if (!runningRef.current || inFlightRef.current) return;
        const video = videoRef.current;
        const canvas = canvasRef.current;
        if (!video || !canvas || video.readyState < 2 || ws.readyState !== WebSocket.OPEN) {
          rafRef.current = window.requestAnimationFrame(sendNextFrame);
          return;
        }
        // Only resize backing store once to avoid expensive GPU/CPU reallocation every frame
        if (canvas.width !== CAPTURE_W || canvas.height !== CAPTURE_H) {
          canvas.width = CAPTURE_W;
          canvas.height = CAPTURE_H;
        }
        const ctx = canvas.getContext('2d');
        if (!ctx) return;
        ctx.save();
        ctx.scale(-1, 1);
        ctx.drawImage(video, -CAPTURE_W, 0, CAPTURE_W, CAPTURE_H);
        ctx.restore();
        const b64 = canvas.toDataURL('image/jpeg', 0.58);
        const cfg = cfgRef.current;
        inFlightRef.current = true;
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
      };

      ws.onopen = () => {
        lastFrameTimeRef.current = performance.now();
        rafRef.current = window.requestAnimationFrame(sendNextFrame);
      };

      ws.onmessage = (ev) => {
        inFlightRef.current = false;
        const now = performance.now();
        const dt = Math.max((now - lastFrameTimeRef.current) / 1000, 0.001);
        lastFrameTimeRef.current = now;
        setFps((prev) => (prev > 0 ? prev * 0.75 + (1 / dt) * 0.25 : 1 / dt));

        try {
          const data = JSON.parse(ev.data);
          if (data.ml_available === false) {
            setLiveStatus(data.status || 'Camera preview active');
            return;
          }
          setHandCount(data.hand_count ?? 0);
          setProgress(data.progress ?? 0);
          setTopK(data.top_k ?? []);
          setLiveStatus(data.status ?? 'Tracking');
          if (typeof data.latency_ms === 'number') {
            setLatencyMs(data.latency_ms);
          }
          drawHandSkeleton(overlayCanvasRef.current, data.landmarks ?? []);

          if (data.committed_raw) {
            void commitToken(
              data.committed_raw,
              Boolean(data.committed_is_word),
              data.committed_translated ?? undefined,
            );
          }
        } catch {
          // ignore malformed packet
        }
        // Immediately request the freshest frame once the server responds (zero queue delay!)
        if (runningRef.current) {
          rafRef.current = window.requestAnimationFrame(sendNextFrame);
        }
      };

      ws.onerror = () => {
        inFlightRef.current = false;
      };

      requestAnimationFrame(() => {
        if (videoRef.current && streamRef.current) {
          videoRef.current.srcObject = streamRef.current;
          videoRef.current.play().catch(() => {});
        }
      });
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
      await playVoice(textToSpeak, outputLang, voiceRate);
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
  const letterLabels =
    curSpec?.letter_labels ??
    (curSpec?.static_labels ?? []).filter((lbl) => !/^\d+$/.test(lbl));
  const numberLabels =
    curSpec?.number_labels ??
    (curSpec?.static_labels ?? []).filter((lbl) => /^\d+$/.test(lbl));
  const hasLetters = curSpec?.has_letters ?? curSpec?.has_static;
  const hasNumbers = curSpec?.has_numbers ?? numberLabels.length > 0;

  const modeOptions: { value: string; label: string }[] = [];
  if (hasLetters) {
    modeOptions.push({ value: 'letters', label: 'Letters' });
  }
  if (hasNumbers) {
    modeOptions.push({ value: 'numbers', label: 'Numbers' });
  }
  if (curSpec?.has_dynamic) {
    modeOptions.push({ value: 'dynamic', label: 'Words' });
  }

  const quickWords = DEFAULT_WORDS;

  const currentVoiceName =
    outputLanguages.find((l) => l.code === outputLang)?.name ?? outputLang;

  return (
    <main className="mx-auto w-full max-w-6xl px-4 pt-2 pb-14 sm:px-6">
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
            className={`cursor-pointer rounded-full py-1.5 text-xs font-medium transition ${
              activeTab === val ? 'bg-white text-[#030712] shadow-xs' : 'text-neutral-500'
            }`}
          >
            {label}
          </button>
        ))}
      </div>

      {/* ── LIVE STUDIO TAB ──────────────────────────────────────────────── */}
      {activeTab === 'live' && (
        <div className="space-y-6">
          {/* Editorial Header Row + Inline Language Pair Bar */}
          <section className="relative pt-2 before:pointer-events-none before:absolute before:inset-x-0 before:top-0 before:-z-10 before:h-40 before:rounded-full before:bg-gradient-to-r before:from-sky-100/75 before:via-white before:to-amber-100/75 before:blur-3xl">
            <div className="flex flex-col justify-between gap-5 lg:flex-row lg:items-end">
              <div>
                <div className="flex items-center gap-3">
                  <h1 className="text-4xl font-medium tracking-[-0.025em] text-[#030712] sm:text-5xl">
                    Live <span className="font-serif-italic">studio</span>
                  </h1>
                  <span
                    className={`mt-1 inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-medium ${
                      camRunning
                        ? 'border-emerald-200 bg-emerald-50 text-emerald-700'
                        : 'border-neutral-200 bg-white text-neutral-500'
                    }`}
                  >
                    <span
                      className={`h-1.5 w-1.5 rounded-full ${
                        camRunning ? 'animate-pulse bg-emerald-500' : 'bg-neutral-400'
                      }`}
                    />
                    {camRunning ? 'Live' : 'Ready'}
                  </span>
                </div>
                <p className="mt-2 max-w-xl text-sm text-neutral-500 sm:text-base">
                  Choose Letters (A–Z), Numbers (0–10), or Words so gestures never collide, or tap
                  any sign below to translate and speak instantly.
                </p>
              </div>

              {/* Clean inline Sign -> Voice pill selector bar */}
              <div className="flex flex-wrap items-center gap-2 rounded-full border border-neutral-200/90 bg-white p-1.5 shadow-2xs">
                <div className="relative inline-flex items-center">
                  <select
                    aria-label="Sign Language"
                    value={signLang}
                    onChange={(e) => {
                      const next = e.target.value;
                      setSignLang(next);
                      const spec = signLanguages.find((s) => s.key === next);
                      if (spec) {
                        setOutputLang(spec.default_output_lang);
                        const specHasLetters = spec.has_letters ?? spec.has_static;
                        const specHasNumbers =
                          spec.has_numbers ??
                          (spec.static_labels ?? []).some((lbl) => /^\d+$/.test(lbl));
                        if (specHasLetters) {
                          setMode('letters');
                        } else if (specHasNumbers) {
                          setMode('numbers');
                        } else if (spec.has_dynamic) {
                          setMode('dynamic');
                        }
                      }
                    }}
                    className="h-9 cursor-pointer appearance-none rounded-full bg-neutral-100 py-0 pr-8 pl-3.5 text-xs font-semibold leading-none text-[#030712] outline-none transition hover:bg-neutral-200/70"
                  >
                    {signLanguages.map((s) => (
                      <option key={s.key} value={s.key}>
                        {s.short}
                      </option>
                    ))}
                  </select>
                  <ChevronDown className="pointer-events-none absolute right-2.5 h-3.5 w-3.5 text-neutral-500" />
                </div>

                <ArrowRight className="h-3.5 w-3.5 text-neutral-400" />

                <div className="relative inline-flex items-center">
                  <select
                    aria-label="Voice Language"
                    value={outputLang}
                    onChange={(e) => setOutputLang(e.target.value)}
                    className="h-9 cursor-pointer appearance-none rounded-full bg-neutral-100 py-0 pr-8 pl-3.5 text-xs font-semibold leading-none text-[#030712] outline-none transition hover:bg-neutral-200/70"
                  >
                    {outputLanguages.map((l) => (
                      <option key={l.code} value={l.code}>
                        {l.name}
                      </option>
                    ))}
                  </select>
                  <ChevronDown className="pointer-events-none absolute right-2.5 h-3.5 w-3.5 text-neutral-500" />
                </div>

                <div className="mx-0.5 hidden h-5 w-px bg-neutral-200 sm:block" />

                <button
                  type="button"
                  role="switch"
                  aria-checked={autoSpeak}
                  onClick={() => setAutoSpeak((v) => !v)}
                  className={`inline-flex h-9 cursor-pointer items-center gap-2 rounded-full px-3.5 text-xs font-medium transition ${
                    autoSpeak
                      ? 'bg-[#030712] text-white'
                      : 'bg-white text-neutral-600 hover:bg-neutral-100'
                  }`}
                >
                  <Volume2 className="h-3.5 w-3.5" />
                  <span>Auto-Speak</span>
                </button>
              </div>
            </div>
          </section>

          {/* Main 2-Column Focal Stage */}
          <div className="grid grid-cols-1 gap-5 lg:grid-cols-[1.52fr_1fr] lg:items-start">
            {/* LEFT: Cinema-Framed Camera Stage */}
            <div className="rounded-[26px] border border-neutral-200/80 bg-neutral-100/70 p-2.5 sm:p-3">
              <div className="relative aspect-[4/3] w-full overflow-hidden rounded-[18px] bg-white">
                {camRunning ? (
                  <>
                    <video
                      ref={videoRef}
                      muted
                      playsInline
                      className="h-full w-full -scale-x-100 object-cover"
                    />
                    <canvas
                      ref={overlayCanvasRef}
                      className="pointer-events-none absolute inset-0 h-full w-full"
                    />
                    <canvas ref={canvasRef} className="hidden" />

                    {/* Floating frosted top telemetry bar */}
                    <div className="absolute top-3.5 right-3.5 left-3.5 flex items-center justify-between gap-2">
                      <span className="inline-flex items-center gap-2 rounded-full border border-white/40 bg-white/85 px-3 py-1.5 font-mono-tabular text-[11px] font-medium text-[#030712] shadow-sm backdrop-blur-md">
                        <span className="h-2 w-2 animate-pulse rounded-full bg-emerald-500" />
                        {fps > 0 ? `${fps.toFixed(1)} FPS` : 'Live'}
                        {latencyMs > 0 ? ` · ${latencyMs.toFixed(0)}ms` : ''} · {handCount} hands
                      </span>

                      <button
                        type="button"
                        onClick={stopCamera}
                        className="inline-flex h-8 cursor-pointer items-center gap-1.5 rounded-full bg-[#030712]/85 px-3.5 text-xs font-medium text-white shadow-sm backdrop-blur-md transition hover:bg-red-600"
                      >
                        <Square className="h-2.5 w-2.5 fill-current" />
                        <span>Stop</span>
                      </button>
                    </div>

                    {/* Floating frosted bottom detection pill */}
                    <div className="absolute right-3.5 bottom-3.5 left-3.5 flex items-center justify-between gap-3 rounded-2xl border border-white/50 bg-white/90 px-4 py-2.5 shadow-sm backdrop-blur-md">
                      <span className="truncate text-sm font-medium text-[#030712]">
                        {liveStatus}
                      </span>
                      <div className="flex shrink-0 items-center gap-2.5">
                        <div className="h-1.5 w-20 overflow-hidden rounded-full bg-neutral-200">
                          <div
                            className="h-full rounded-full bg-[#030712] transition-all duration-75"
                            style={{ width: `${Math.round(progress * 100)}%` }}
                          />
                        </div>
                        <span className="font-mono-tabular w-9 text-right text-xs font-medium text-neutral-600">
                          {Math.round(progress * 100)}%
                        </span>
                      </div>
                    </div>
                  </>
                ) : (
                  <div className="relative flex h-full w-full flex-col items-center justify-center bg-gradient-to-br from-white via-sky-50/35 to-amber-50/35 p-8 text-center">
                    <span className="mb-5 inline-flex h-14 w-14 items-center justify-center rounded-full border border-neutral-200 bg-white text-[#030712] shadow-2xs">
                      <Camera className="h-6 w-6" strokeWidth={1.6} />
                    </span>

                    <h2 className="text-xl font-medium tracking-tight text-[#030712]">
                      {camError ? 'Camera access needed' : 'Ready when you are'}
                    </h2>
                    <p className="mt-1.5 max-w-sm text-sm leading-relaxed text-neutral-500">
                      {camError ||
                        'Start your webcam to recognize live hand signs, or tap any sign word on the right to preview voice translation.'}
                    </p>

                    <button
                      type="button"
                      onClick={startCamera}
                      className="group relative mt-6 inline-flex h-11 cursor-pointer items-center overflow-hidden rounded-full bg-[#030712] p-1 ps-13 pe-6 text-sm font-medium text-white transition-all duration-500 hover:ps-6 hover:pe-13"
                    >
                      <span className="relative z-10 whitespace-nowrap transition-all duration-500">
                        Start Camera
                      </span>
                      <span className="absolute left-1 flex h-9 w-9 items-center justify-center rounded-full bg-white text-[#030712] transition-all duration-500 group-hover:left-[calc(100%-40px)] group-hover:rotate-45">
                        <ArrowUpRight className="h-4 w-4" />
                      </span>
                    </button>

                    {overview && !overview.ml_available && (
                      <p className="mt-4 font-mono-tabular text-[11px] text-neutral-400">
                        Preview mode · Webcam displays live; install Python 3.10 requirements for ML inference
                      </p>
                    )}
                  </div>
                )}
              </div>

              {/* Clean docked transport footer directly beneath the camera frame */}
              <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2 px-1.5 pb-0.5">
                <div className="inline-flex rounded-full bg-white p-1 shadow-2xs">
                  {modeOptions.map((m) => (
                    <button
                      key={m.value}
                      type="button"
                      onClick={() => setMode(m.value)}
                      className={`cursor-pointer rounded-full px-3.5 py-1 text-xs font-medium transition ${
                        mode === m.value
                          ? 'bg-[#030712] text-white'
                          : 'text-neutral-500 hover:text-[#030712]'
                      }`}
                    >
                      {m.label}
                    </button>
                  ))}
                </div>

                <div className="flex items-center gap-2">
                  <span className="font-mono-tabular hidden text-xs text-neutral-500 sm:inline">
                    {Math.round(confTh * 100)}% conf · {dwellS.toFixed(1)}s hold
                  </span>
                  <button
                    type="button"
                    onClick={() => setShowGuide((v) => !v)}
                    className={`inline-flex h-8 cursor-pointer items-center gap-1.5 rounded-full border px-3 text-xs font-medium transition ${
                      showGuide
                        ? 'border-[#030712] bg-[#030712] text-white'
                        : 'border-neutral-200 bg-white text-neutral-700 hover:bg-neutral-50'
                    }`}
                  >
                    <BookOpen className="h-3.5 w-3.5" />
                    <span>Sign Guide</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => setShowTuning((v) => !v)}
                    className={`inline-flex h-8 cursor-pointer items-center gap-1.5 rounded-full border px-3 text-xs font-medium transition ${
                      showTuning
                        ? 'border-[#030712] bg-[#030712] text-white'
                        : 'border-neutral-200 bg-white text-neutral-700 hover:bg-neutral-50'
                    }`}
                  >
                    <SlidersHorizontal className="h-3.5 w-3.5" />
                    <span>Tuning</span>
                  </button>
                </div>
              </div>

              {/* Live Letter Sign Guide with images + cues when Letters mode is active */}
              {mode === 'letters' && letterLabels.length > 0 && (
                <div className="mt-2.5 rounded-[16px] border border-neutral-200/90 bg-white p-3.5">
                  <div className="mb-2 flex flex-wrap items-center justify-between gap-1">
                    <span className="text-[11px] font-semibold tracking-wider text-[#030712] uppercase">
                      Letter Sign Guide ({curSpec?.short ?? signLang.toUpperCase()} — {letterLabels.length} signs)
                    </span>
                    <span className="text-[10px] text-neutral-500">
                      Numbers disabled · <span className="font-semibold text-emerald-700">1H</span>=1 skeleton,{' '}
                      <span className="font-semibold text-sky-700">2H</span>=2 skeletons · tap to add
                    </span>
                  </div>
                  <div className="grid max-h-72 grid-cols-3 gap-1.5 overflow-y-auto pr-1 sm:grid-cols-5 md:grid-cols-6">
                    {letterLabels.map((lbl) => {
                      const origIdx = (curSpec?.static_labels ?? []).indexOf(lbl);
                      const isAscii = /^[\x00-\x7F]+$/.test(lbl);
                      const file = isAscii ? lbl : String(origIdx >= 0 ? origIdx : 0).padStart(2, '0');
                      const hint = signLang === 'isl' ? ISL_LETTER_HINTS[lbl] : undefined;
                      return (
                        <button
                          key={`lc-${signLang}-${lbl}`}
                          type="button"
                          onClick={() => commitToken(lbl, false)}
                          className={`flex cursor-pointer flex-col overflow-hidden rounded-xl border bg-neutral-50/70 text-left transition hover:border-[#030712] ${
                            hint?.warn ? 'border-amber-300' : 'border-neutral-200/80'
                          }`}
                        >
                          <div className="relative w-full">
                            <img
                              src={`/guides/${signLang}/${encodeURIComponent(file)}.jpg`}
                              alt={`Letter ${lbl}`}
                              loading="lazy"
                              className="aspect-square w-full object-cover"
                            />
                            {hint && (
                              <span
                                className={`absolute top-1 right-1 rounded-full px-1.5 py-0.5 text-[9px] font-bold leading-none text-white ${
                                  hint.hands === '2H' ? 'bg-sky-600/90' : 'bg-emerald-600/90'
                                }`}
                              >
                                {hint.hands}
                              </span>
                            )}
                          </div>
                          <div className="px-1.5 py-1">
                            <div className="flex items-center justify-between gap-1">
                              <span className="font-mono-tabular text-xs font-bold text-[#030712]">
                                {lbl}
                              </span>
                              {hint?.warn && (
                                <span className="truncate text-[8px] font-semibold text-amber-700">
                                  ⚠
                                </span>
                              )}
                            </div>
                            {hint && (
                              <p className="mt-0.5 line-clamp-2 text-[9px] leading-tight text-neutral-500">
                                {hint.warn ? `${hint.cue} · ${hint.warn}` : hint.cue}
                              </p>
                            )}
                          </div>
                        </button>
                      );
                    })}
                  </div>
                </div>
              )}

              {/* Live Number Sign Guide when Numbers mode is active */}
              {mode === 'numbers' && numberLabels.length > 0 && (
                <div className="mt-2.5 rounded-[16px] border border-sky-200/80 bg-sky-50/70 p-3.5">
                  <div className="mb-2 flex flex-wrap items-center justify-between gap-1">
                    <span className="text-[11px] font-semibold tracking-wider text-sky-800 uppercase">
                      Number Sign Guide — Digits Only ({numberLabels[0]}–{numberLabels[numberLabels.length - 1]})
                    </span>
                    <span className="text-[10px] text-sky-700">
                      Letters disabled · 0 (O-ring) &amp; 10 (2 open palms) included
                    </span>
                  </div>
                  <div className="grid grid-cols-4 gap-1.5 sm:grid-cols-6">
                    {numberLabels.map((digit) => {
                      const hint = signLang === 'isl' ? ISL_NUMBER_HINTS[digit] : undefined;
                      return (
                        <button
                          key={digit}
                          type="button"
                          onClick={() => commitToken(digit, false)}
                          className="flex cursor-pointer flex-col overflow-hidden rounded-xl border border-sky-200/80 bg-white text-left transition hover:border-sky-500"
                        >
                          <div className="relative w-full">
                            <img
                              src={`/guides/${signLang}/${encodeURIComponent(digit)}.jpg`}
                              alt={`Number ${digit}`}
                              loading="lazy"
                              className="aspect-square w-full object-cover"
                            />
                            {hint && (
                              <span
                                className={`absolute top-1 right-1 rounded-full px-1.5 py-0.5 text-[9px] font-bold leading-none text-white ${
                                  hint.hands === '2H' ? 'bg-sky-600/90' : 'bg-emerald-600/90'
                                }`}
                              >
                                {hint.hands}
                              </span>
                            )}
                          </div>
                          <div className="px-1.5 py-1 text-center">
                            <div className="font-mono-tabular text-xs font-bold text-[#030712]">
                              {digit}
                            </div>
                            {hint && (
                              <div className="truncate text-[9px] leading-tight text-neutral-500">
                                {hint.cue}
                              </div>
                            )}
                          </div>
                        </button>
                      );
                    })}
                  </div>
                </div>
              )}

              {/* Live Word Gesture Reference when Words mode is active */}
              {mode === 'dynamic' && (
                <div className="mt-2.5 rounded-[16px] border border-emerald-200/80 bg-emerald-50/70 p-3.5">
                  <div className="mb-2 flex items-center justify-between">
                    <span className="text-[11px] font-semibold tracking-wider text-emerald-800 uppercase">
                      Word Gesture Reference — Instant Detection (19 signs)
                    </span>
                  </div>
                  <div className="grid grid-cols-2 gap-1.5 sm:grid-cols-3 md:grid-cols-4">
                    {EASY_WORD_GUIDE.map((item) => (
                      <button
                        key={item.word}
                        type="button"
                        onClick={() => commitToken(item.word, true)}
                        className="flex cursor-pointer flex-col items-start rounded-xl border border-emerald-200/70 bg-white px-2.5 py-1.5 text-left transition hover:border-emerald-500"
                      >
                        <span className="text-[11px] font-semibold text-[#030712]">
                          {item.word.replace(/_/g, ' ')}
                        </span>
                        <span className="text-[10px] leading-tight text-neutral-500">{item.cue}</span>
                      </button>
                    ))}
                  </div>
                </div>
              )}

              {/* Expandable Tuning Drawer integrated cleanly under transport bar */}
              {showTuning && (
                <div className="mt-2.5 grid grid-cols-1 gap-3 rounded-[16px] bg-white p-4 sm:grid-cols-3">
                  <label className="space-y-1.5">
                    <div className="flex justify-between text-xs">
                      <span className="text-neutral-500">Confidence</span>
                      <span className="font-mono-tabular font-medium text-[#030712]">
                        {Math.round(confTh * 100)}%
                      </span>
                    </div>
                    <input
                      type="range"
                      min={0.4}
                      max={0.95}
                      step={0.05}
                      value={confTh}
                      onChange={(e) => setConfTh(parseFloat(e.target.value))}
                      className="w-full accent-[#030712]"
                    />
                  </label>

                  <label className="space-y-1.5">
                    <div className="flex justify-between text-xs">
                      <span className="text-neutral-500">Dwell Hold</span>
                      <span className="font-mono-tabular font-medium text-[#030712]">
                        {dwellS.toFixed(1)}s
                      </span>
                    </div>
                    <input
                      type="range"
                      min={0.3}
                      max={1.5}
                      step={0.1}
                      value={dwellS}
                      onChange={(e) => setDwellS(parseFloat(e.target.value))}
                      className="w-full accent-[#030712]"
                    />
                  </label>

                  <label className="space-y-1.5">
                    <div className="flex justify-between text-xs">
                      <span className="text-neutral-500">Voice Speed</span>
                      <span className="font-mono-tabular font-medium text-[#030712]">
                        {voiceRate.toFixed(2)}x
                      </span>
                    </div>
                    <input
                      type="range"
                      min={0.8}
                      max={1.3}
                      step={0.05}
                      value={voiceRate}
                      onChange={(e) => setVoiceRate(parseFloat(e.target.value))}
                      className="w-full accent-[#030712]"
                    />
                  </label>
                </div>
              )}

              {/* Expandable Visual Sign Reference Guide */}
              {showGuide && (() => {
                const activeSpec = signLanguages.find((s) => s.key === signLang);
                const labels =
                  mode === 'numbers'
                    ? numberLabels
                    : mode === 'letters'
                      ? letterLabels
                      : activeSpec?.static_labels ?? [];
                const sectionTitle =
                  mode === 'numbers'
                    ? 'Number Signs'
                    : mode === 'letters'
                      ? 'Letter Signs'
                      : 'Reference Signs';
                return (
                  <div className="mt-2.5 rounded-[16px] bg-white p-4">
                    <div className="mb-3 flex items-center justify-between">
                      <span className="text-xs font-semibold text-[#030712]">
                        {activeSpec?.name ?? signLang.toUpperCase()} — {sectionTitle}
                      </span>
                      <span className="text-[11px] text-neutral-500">
                        {labels.length} signs · 1-hand works Left or Right
                      </span>
                    </div>
                    <div className="grid max-h-72 grid-cols-5 gap-2 overflow-y-auto pr-1 sm:grid-cols-7">
                      {labels.map((lbl) => {
                        const origIdx = (activeSpec?.static_labels ?? []).indexOf(lbl);
                        const isAscii = /^[\x00-\x7F]+$/.test(lbl);
                        const file = isAscii ? lbl : String(origIdx >= 0 ? origIdx : 0).padStart(2, '0');
                        return (
                          <div
                            key={`${signLang}-${lbl}`}
                            className="overflow-hidden rounded-lg border border-neutral-200 bg-neutral-50 text-center"
                          >
                            <img
                              src={`/guides/${signLang}/${encodeURIComponent(file)}.jpg`}
                              alt={`Sign ${lbl}`}
                              loading="lazy"
                              className="aspect-square w-full object-cover"
                            />
                            <div className="py-1 font-mono-tabular text-[11px] font-semibold text-[#030712]">
                              {lbl}
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                );
              })()}
            </div>

            {/* RIGHT: Quiet feature-01 Mat — Hero Voice Output, Confidence, Sign Pad */}
            <div className="space-y-3 rounded-[26px] border border-neutral-200/80 bg-neutral-100/70 p-2.5 sm:p-3">
              {/* Card 1: Hero Translated Voice Output */}
              <div className="rounded-[18px] bg-white p-5 sm:p-6">
                <div className="flex items-center justify-between gap-2">
                  <span className="inline-flex items-center gap-1.5 rounded-full bg-neutral-100 px-2.5 py-1 text-[11px] font-medium text-neutral-600">
                    {currentVoiceName}
                  </span>

                  <div className="flex items-center gap-1">
                    <button
                      type="button"
                      title="Space"
                      onClick={() =>
                        setCanonicalText((p) => (p && !p.endsWith(' ') ? `${p} ` : p))
                      }
                      className="inline-flex h-7 w-7 cursor-pointer items-center justify-center rounded-full text-neutral-500 transition hover:bg-neutral-100 hover:text-[#030712]"
                    >
                      <Space className="h-3.5 w-3.5" />
                    </button>
                    <button
                      type="button"
                      title="Backspace"
                      onClick={() => setCanonicalText((p) => p.slice(0, -1))}
                      className="inline-flex h-7 w-7 cursor-pointer items-center justify-center rounded-full text-neutral-500 transition hover:bg-neutral-100 hover:text-[#030712]"
                    >
                      <Delete className="h-3.5 w-3.5" />
                    </button>
                    <button
                      type="button"
                      title="Copy translation"
                      disabled={!translatedText && !canonicalText}
                      onClick={handleCopy}
                      className="inline-flex h-7 w-7 cursor-pointer items-center justify-center rounded-full text-neutral-500 transition hover:bg-neutral-100 hover:text-[#030712] disabled:opacity-35"
                    >
                      {copied ? (
                        <Check className="h-3.5 w-3.5 text-emerald-600" />
                      ) : (
                        <Copy className="h-3.5 w-3.5" />
                      )}
                    </button>
                    <button
                      type="button"
                      title="Clear sentence"
                      disabled={!canonicalText}
                      onClick={() => {
                        setCanonicalText('');
                        setTranslatedText('');
                      }}
                      className="inline-flex h-7 w-7 cursor-pointer items-center justify-center rounded-full text-neutral-500 transition hover:bg-neutral-100 hover:text-[#030712] disabled:opacity-35"
                    >
                      <RotateCcw className="h-3.5 w-3.5" />
                    </button>
                  </div>
                </div>

                <div className="mt-4 min-h-[88px]">
                  {translatedText ? (
                    <p className="text-3xl font-medium leading-snug tracking-tight text-[#030712] break-words">
                      {translatedText}
                    </p>
                  ) : (
                    <p className="text-lg font-normal leading-relaxed text-neutral-400">
                      Recognized signs will appear translated here in {currentVoiceName}.
                    </p>
                  )}
                </div>

                {canonicalText.trim() && (
                  <div className="mt-2 font-mono-tabular text-[11px] uppercase tracking-wider text-neutral-400 break-words">
                    {canonicalText.trim()}
                  </div>
                )}

                <button
                  type="button"
                  onClick={handleSpeakSentence}
                  disabled={!translatedText && !canonicalText}
                  className="mt-5 flex h-11 w-full cursor-pointer items-center justify-center gap-2 rounded-full bg-[#030712] text-sm font-medium text-white transition hover:bg-neutral-800 disabled:cursor-default disabled:opacity-35"
                >
                  {speaking ? (
                    <>
                      <WaveformIcon />
                      <span>Speaking...</span>
                    </>
                  ) : (
                    <>
                      <Volume2 className="h-4 w-4" />
                      <span>Speak Sentence</span>
                    </>
                  )}
                </button>
              </div>

              {/* Card 2: Live Candidate Confidence */}
              <div className="rounded-[18px] bg-white p-5">
                <div className="mb-3 flex items-center justify-between">
                  <span className="text-xs font-medium text-neutral-500">Top Candidates</span>
                  <span className="font-mono-tabular text-[11px] text-neutral-400">
                    {Math.round(progress * 100)}% dwell
                  </span>
                </div>

                <div className="space-y-2">
                  {[0, 1, 2].map((idx) => {
                    const item = topK[idx];
                    const pct = item ? Math.round(item.prob * 100) : 0;
                    const isTop = idx === 0 && pct > 0;
                    return (
                      <div key={idx} className="flex items-center gap-3 text-xs">
                        <span
                          className={`w-24 truncate ${
                            isTop ? 'font-semibold text-[#030712]' : 'font-medium text-neutral-500'
                          }`}
                        >
                          {item ? item.localized : '—'}
                        </span>
                        <div className="h-2 flex-1 overflow-hidden rounded-full bg-neutral-100">
                          <div
                            className={`h-full rounded-full transition-all duration-100 ${
                              isTop ? 'bg-[#030712]' : 'bg-neutral-300'
                            }`}
                            style={{ width: `${pct}%` }}
                          />
                        </div>
                        <span className="font-mono-tabular w-9 text-right text-neutral-500">
                          {pct}%
                        </span>
                      </div>
                    );
                  })}
                </div>
              </div>

              {/* Card 3: Quick Sign Pad */}
              <div className="rounded-[18px] bg-white p-5">
                <div className="mb-2.5 flex items-center justify-between">
                  <span className="text-xs font-medium text-neutral-500">Quick Sign Pad</span>
                  <span className="text-[11px] text-neutral-400">Tap to translate &amp; speak</span>
                </div>

                <div className="flex flex-wrap gap-1.5">
                  {mode === 'numbers' && numberLabels.length > 0
                    ? numberLabels.map((digit) => (
                        <button
                          key={digit}
                          type="button"
                          onClick={() => commitToken(digit, false)}
                          className="cursor-pointer rounded-full border border-sky-200/90 bg-sky-50/70 px-3.5 py-1 font-mono-tabular text-xs font-semibold text-sky-900 transition hover:border-[#030712] hover:bg-[#030712] hover:text-white"
                        >
                          {digit}
                        </button>
                      ))
                    : quickWords.map((raw) => (
                        <button
                          key={raw}
                          type="button"
                          onClick={() => commitToken(raw, true)}
                          className="cursor-pointer rounded-full border border-neutral-200/90 bg-neutral-50/70 px-3 py-1 text-xs font-medium text-neutral-700 transition hover:border-[#030712] hover:bg-[#030712] hover:text-white"
                        >
                          {raw.replace(/_/g, ' ')}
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
                    placeholder="Type a word or phrase..."
                    className="h-9 flex-1 rounded-full border border-neutral-200 bg-neutral-50/60 px-3.5 text-xs text-[#030712] placeholder:text-neutral-400 outline-none focus:border-[#030712]"
                  />
                  <button
                    type="button"
                    onClick={handleAddCustomSign}
                    className="h-9 cursor-pointer rounded-full bg-neutral-100 px-4 text-xs font-medium text-[#030712] transition hover:bg-neutral-200"
                  >
                    Add
                  </button>
                </div>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* ── EVALUATION TAB ───────────────────────────────────────────────── */}
      {activeTab === 'evaluation' && <EvaluationView evaluations={evaluations} />}

      {/* ── DATASET TAB ──────────────────────────────────────────────────── */}
      {activeTab === 'dataset' && <DatasetView datasets={datasets} />}
    </main>
  );
}
