import { useEffect, useState } from 'react';
import { Maximize2, X } from 'lucide-react';
import type { EvaluationItem } from '../../types';

interface EvaluationViewProps {
  evaluations: EvaluationItem[];
}

export function EvaluationView({ evaluations }: EvaluationViewProps) {
  const [filter, setFilter] = useState<'all' | 'static' | 'dynamic'>('all');
  const [lightbox, setLightbox] = useState<{ src: string; title: string } | null>(null);

  useEffect(() => {
    if (!lightbox) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setLightbox(null);
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [lightbox]);

  const visible = evaluations.filter((ev) => filter === 'all' || ev.kind === filter);
  const avgAcc =
    visible.length > 0
      ? (visible.reduce((acc, e) => acc + e.test_accuracy, 0) / visible.length) * 100
      : 0;
  const totalSamples = visible.reduce((acc, e) => acc + e.test_samples, 0);
  const totalClasses = visible.reduce((acc, e) => acc + e.num_classes, 0);

  return (
    <div className="space-y-8">
      {/* Editorial Header matching Landing hero-01 */}
      <section className="relative pt-2 pb-2 before:pointer-events-none before:absolute before:inset-x-0 before:top-0 before:-z-10 before:h-40 before:rounded-full before:bg-gradient-to-r before:from-sky-100/70 before:via-white before:to-amber-100/70 before:blur-3xl">
        <div className="flex flex-col justify-between gap-5 md:flex-row md:items-end">
          <div>
            <h1 className="text-4xl font-medium tracking-[-0.025em] text-[#030712] sm:text-5xl">
              Model <span className="font-serif-italic">evaluation</span>
            </h1>
            <p className="mt-2 max-w-xl text-sm text-neutral-500 sm:text-base">
              Test-set accuracy, inference latency, training curves, and confusion matrices
              across every trained sign model.
            </p>
          </div>

          <div className="inline-flex w-fit rounded-full bg-neutral-100 p-1">
            {(
              [
                ['all', 'All Models'],
                ['static', 'Static'],
                ['dynamic', 'Words'],
              ] as const
            ).map(([val, label]) => (
              <button
                key={val}
                type="button"
                onClick={() => setFilter(val)}
                className={`cursor-pointer rounded-full px-4 py-1.5 text-xs font-medium transition ${
                  filter === val
                    ? 'bg-white text-[#030712] shadow-xs'
                    : 'text-neutral-500 hover:text-[#030712]'
                }`}
              >
                {label}
              </button>
            ))}
          </div>
        </div>

        {/* Summary KPI Strip */}
        <div className="mt-6 grid grid-cols-2 gap-3 sm:grid-cols-4">
          {[
            { label: 'Models Shown', value: String(visible.length) },
            { label: 'Mean Accuracy', value: visible.length ? `${avgAcc.toFixed(2)}%` : '—' },
            { label: 'Total Classes', value: String(totalClasses) },
            { label: 'Test Samples', value: totalSamples.toLocaleString() },
          ].map((stat) => (
            <div
              key={stat.label}
              className="rounded-2xl border border-neutral-200/80 bg-white/90 px-5 py-4"
            >
              <div className="text-xs text-neutral-500">{stat.label}</div>
              <div className="font-mono-tabular mt-1 text-2xl font-semibold tracking-tight text-[#030712]">
                {stat.value}
              </div>
            </div>
          ))}
        </div>
      </section>

      {/* Model Cards in calm feature-01 framed mats */}
      <div className="space-y-6">
        {visible.map((ev) => (
          <div
            key={ev.id}
            className="rounded-[24px] border border-neutral-200/80 bg-neutral-100/70 p-2.5 sm:p-3"
          >
            <div className="rounded-[18px] bg-white p-6 sm:p-7">
              <div className="flex flex-wrap items-center justify-between gap-4 border-b border-neutral-100 pb-5">
                <div>
                  <span className="inline-flex rounded-full bg-neutral-100 px-3 py-0.5 font-mono-tabular text-[11px] font-medium uppercase tracking-wider text-neutral-600">
                    {ev.kind_label}
                  </span>
                  <h2 className="mt-2 text-2xl font-medium tracking-tight text-[#030712]">
                    {ev.sign_lang_name}
                  </h2>
                </div>

                <div className="flex items-center gap-6">
                  <div className="text-right">
                    <div className="text-[11px] uppercase tracking-wider text-neutral-400">
                      Test Accuracy
                    </div>
                    <div className="font-mono-tabular text-3xl font-semibold tracking-tight text-[#030712]">
                      {(ev.test_accuracy * 100).toFixed(2)}%
                    </div>
                  </div>
                </div>
              </div>

              <div className="mt-4 grid grid-cols-3 gap-3 sm:max-w-lg">
                <div className="rounded-xl bg-neutral-50 px-4 py-3">
                  <div className="text-[11px] text-neutral-500">Classes</div>
                  <div className="font-mono-tabular mt-0.5 text-lg font-semibold text-[#030712]">
                    {ev.num_classes}
                  </div>
                </div>
                <div className="rounded-xl bg-neutral-50 px-4 py-3">
                  <div className="text-[11px] text-neutral-500">Samples</div>
                  <div className="font-mono-tabular mt-0.5 text-lg font-semibold text-[#030712]">
                    {ev.test_samples}
                  </div>
                </div>
                <div className="rounded-xl bg-neutral-50 px-4 py-3">
                  <div className="text-[11px] text-neutral-500">Latency</div>
                  <div className="font-mono-tabular mt-0.5 text-lg font-semibold text-[#030712]">
                    {ev.mean_inference_ms != null ? `${ev.mean_inference_ms.toFixed(1)} ms` : '—'}
                  </div>
                </div>
              </div>

              {(ev.curves_url || ev.confusion_url) && (
                <div className="mt-5 grid grid-cols-1 items-start gap-4 md:grid-cols-2">
                  {ev.curves_url && (
                    <button
                      type="button"
                      onClick={() =>
                        setLightbox({
                          src: ev.curves_url!,
                          title: `${ev.short} — Training Curves`,
                        })
                      }
                      className="group relative cursor-zoom-in overflow-hidden rounded-2xl border border-neutral-200/80 bg-neutral-50/50 p-3 text-left transition hover:border-neutral-400"
                    >
                      <img
                        src={ev.curves_url}
                        alt={`${ev.short} training curves`}
                        className="w-full rounded-xl bg-white object-contain"
                      />
                      <div className="mt-2.5 flex items-center justify-between px-1 text-xs text-neutral-500">
                        <span className="font-medium text-neutral-700">Training Curves</span>
                        <span className="inline-flex items-center gap-1 opacity-70 transition group-hover:opacity-100">
                          <Maximize2 className="h-3 w-3" />
                          Expand
                        </span>
                      </div>
                    </button>
                  )}

                  {ev.confusion_url && (
                    <button
                      type="button"
                      onClick={() =>
                        setLightbox({
                          src: ev.confusion_url!,
                          title: `${ev.short} — Confusion Matrix`,
                        })
                      }
                      className="group relative cursor-zoom-in overflow-hidden rounded-2xl border border-neutral-200/80 bg-neutral-50/50 p-3 text-left transition hover:border-neutral-400"
                    >
                      <img
                        src={ev.confusion_url}
                        alt={`${ev.short} confusion matrix`}
                        className="w-full rounded-xl bg-white object-contain"
                      />
                      <div className="mt-2.5 flex items-center justify-between px-1 text-xs text-neutral-500">
                        <span className="font-medium text-neutral-700">Confusion Matrix</span>
                        <span className="inline-flex items-center gap-1 opacity-70 transition group-hover:opacity-100">
                          <Maximize2 className="h-3 w-3" />
                          Expand
                        </span>
                      </div>
                    </button>
                  )}
                </div>
              )}
            </div>
          </div>
        ))}
      </div>

      {/* Lightbox modal for inspecting evaluation charts */}
      {lightbox && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/50 p-4 backdrop-blur-xs"
          onClick={() => setLightbox(null)}
        >
          <div
            className="max-h-[90vh] w-full max-w-4xl overflow-auto rounded-2xl bg-white p-4 shadow-2xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="mb-3 flex items-center justify-between px-1">
              <h3 className="text-sm font-semibold text-[#030712]">{lightbox.title}</h3>
              <button
                type="button"
                aria-label="Close chart preview"
                onClick={() => setLightbox(null)}
                className="inline-flex h-8 w-8 cursor-pointer items-center justify-center rounded-full bg-neutral-100 text-neutral-700 hover:bg-neutral-200"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
            <img
              src={lightbox.src}
              alt={lightbox.title}
              className="mx-auto w-full rounded-xl border border-neutral-100 bg-white object-contain"
            />
          </div>
        </div>
      )}
    </div>
  );
}
