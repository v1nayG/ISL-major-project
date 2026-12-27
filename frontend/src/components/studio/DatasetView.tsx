import { useState } from 'react';
import type { DatasetItem } from '../../types';

interface DatasetViewProps {
  datasets: DatasetItem[];
}

export function DatasetView({ datasets }: DatasetViewProps) {
  const [selectedLang, setSelectedLang] = useState<string>('all');

  const visible = datasets.filter((ds) => {
    if (selectedLang === 'all') return true;
    return ds.id.toLowerCase().startsWith(selectedLang);
  });

  const totalClasses = visible.reduce((sum, ds) => sum + ds.num_classes, 0);
  const totalSamples = visible.reduce((sum, ds) => sum + ds.total_samples, 0);

  return (
    <div className="space-y-8">
      <section className="relative pt-2 pb-2 before:pointer-events-none before:absolute before:inset-x-0 before:top-0 before:-z-10 before:h-40 before:rounded-full before:bg-gradient-to-r before:from-sky-100/70 before:via-white before:to-amber-100/70 before:blur-3xl">
        <div className="flex flex-col justify-between gap-5 md:flex-row md:items-end">
          <div>
            <h1 className="text-4xl font-medium tracking-[-0.025em] text-[#030712] sm:text-5xl">
              Dataset <span className="font-serif-italic">distribution</span>
            </h1>
            <p className="mt-2 max-w-xl text-sm text-neutral-500 sm:text-base">
              Sample counts per class across Indian, Marathi, and American Sign Language
              vocabularies.
            </p>
          </div>

          <div className="inline-flex w-fit rounded-full bg-neutral-100 p-1">
            {(
              [
                ['all', 'All'],
                ['isl', 'ISL'],
                ['marathi', 'Marathi'],
                ['asl', 'ASL'],
              ] as const
            ).map(([val, label]) => (
              <button
                key={val}
                type="button"
                onClick={() => setSelectedLang(val)}
                className={`cursor-pointer rounded-full px-4 py-1.5 text-xs font-medium transition ${
                  selectedLang === val
                    ? 'bg-white text-[#030712] shadow-xs'
                    : 'text-neutral-500 hover:text-[#030712]'
                }`}
              >
                {label}
              </button>
            ))}
          </div>
        </div>

        <div className="mt-6 grid grid-cols-2 gap-3 sm:max-w-md">
          <div className="rounded-2xl border border-neutral-200/80 bg-white/90 px-5 py-4">
            <div className="text-xs text-neutral-500">Total Classes</div>
            <div className="font-mono-tabular mt-1 text-2xl font-semibold text-[#030712]">
              {totalClasses}
            </div>
          </div>
          <div className="rounded-2xl border border-neutral-200/80 bg-white/90 px-5 py-4">
            <div className="text-xs text-neutral-500">Total Samples</div>
            <div className="font-mono-tabular mt-1 text-2xl font-semibold text-[#030712]">
              {totalSamples.toLocaleString()}
            </div>
          </div>
        </div>
      </section>

      <div className="space-y-6">
        {visible.map((ds) => {
          const maxCount = Math.max(...ds.counts.map((c) => c.count), 1);
          return (
            <div
              key={ds.id}
              className="rounded-[24px] border border-neutral-200/80 bg-neutral-100/70 p-2.5 sm:p-3"
            >
              <div className="rounded-[18px] bg-white p-6 sm:p-7">
                <div className="flex flex-wrap items-center justify-between gap-3 border-b border-neutral-100 pb-4">
                  <div>
                    <span className="inline-flex rounded-full bg-neutral-100 px-3 py-0.5 font-mono-tabular text-[11px] font-medium uppercase tracking-wider text-neutral-600">
                      {ds.source === 'local_npy' ? 'Local .npy recordings' : 'Evaluated test split'}
                    </span>
                    <h2 className="mt-2 text-xl font-medium tracking-tight text-[#030712]">
                      {ds.title}
                    </h2>
                  </div>
                  <div className="flex gap-2 font-mono-tabular text-xs">
                    <span className="rounded-full bg-neutral-100 px-3 py-1 font-medium text-neutral-700">
                      {ds.num_classes} classes
                    </span>
                    <span className="rounded-full bg-[#030712] px-3 py-1 font-medium text-white">
                      {ds.total_samples} samples
                    </span>
                  </div>
                </div>

                <div className="mt-5 grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-3">
                  {ds.counts.map((item) => (
                    <div
                      key={item.label}
                      className="flex items-center gap-3 rounded-xl bg-neutral-50 px-3.5 py-2.5"
                    >
                      <span className="w-28 truncate font-mono-tabular text-xs font-medium text-[#030712]">
                        {item.label}
                      </span>
                      <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-neutral-200/80">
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
            </div>
          );
        })}
      </div>
    </div>
  );
}
