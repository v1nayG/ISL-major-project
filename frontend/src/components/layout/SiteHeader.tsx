import { useEffect, useState } from 'react';
import { ArrowUpRight, LogOut } from 'lucide-react';
import type { PageRoute, User } from '../../types';
import { Avatar } from '../ui/avatar';

export type StudioTab = 'live' | 'evaluation' | 'dataset';

interface SiteHeaderProps {
  page: PageRoute;
  user: User | null;
  studioTab?: StudioTab;
  onStudioTabChange?: (tab: StudioTab) => void;
  onNavigate: (page: PageRoute) => void;
  onSignOut: () => void;
}

export function BrandMark() {
  return (
    <span className="inline-flex h-9 w-9 items-center justify-center rounded-full bg-[#030712] text-white shrink-0">
      <svg width="17" height="17" viewBox="0 0 24 24" fill="none" aria-hidden="true">
        <path
          d="M7 14.5V9.5M12 16.5V7.5M17 14.5V10.5"
          stroke="currentColor"
          strokeWidth="2.1"
          strokeLinecap="round"
        />
      </svg>
    </span>
  );
}

/** Signature pill CTA button (arrow circle sweeps left to right on hover) */
export function PillActionButton({
  label,
  onClick,
  size = 'md',
}: {
  label: string;
  onClick: () => void;
  size?: 'md' | 'lg';
}) {
  const isLg = size === 'lg';
  return (
    <button
      type="button"
      onClick={onClick}
      className={`group relative inline-flex w-fit cursor-pointer items-center overflow-hidden rounded-full bg-[#030712] font-medium text-white transition-all duration-500 ${
        isLg ? 'h-12 p-1 ps-14 pe-6 text-sm hover:ps-6 hover:pe-14' : 'h-10 p-1 ps-12 pe-5 text-sm hover:ps-5 hover:pe-12'
      }`}
    >
      <span className="relative z-10 whitespace-nowrap transition-all duration-500">{label}</span>
      <span
        className={`absolute left-1 flex items-center justify-center rounded-full bg-white text-[#030712] transition-all duration-500 group-hover:rotate-45 ${
          isLg
            ? 'h-10 w-10 group-hover:left-[calc(100%-44px)]'
            : 'h-8 w-8 group-hover:left-[calc(100%-36px)]'
        }`}
      >
        <ArrowUpRight className="h-4 w-4" />
      </span>
    </button>
  );
}

/**
 * Floating pill navigation header adapted directly from shadcnspace/blocks/hero-01/header.tsx.
 * Uniform across Landing, Auth, and Studio views.
 */
export function SiteHeader({
  page,
  user,
  studioTab = 'live',
  onStudioTabChange,
  onNavigate,
  onSignOut,
}: SiteHeaderProps) {
  const [sticky, setSticky] = useState(false);

  useEffect(() => {
    const onScroll = () => setSticky(window.scrollY >= 32);
    window.addEventListener('scroll', onScroll, { passive: true });
    return () => window.removeEventListener('scroll', onScroll);
  }, []);

  return (
    <header
      className={`sticky top-0 z-50 flex h-20 w-full items-center justify-center px-4 transition-colors duration-300 ${
        sticky ? 'bg-white/95 backdrop-blur-md' : 'bg-transparent'
      }`}
    >
      <div
        className={`flex h-fit w-full max-w-6xl items-center justify-between gap-4 transition-all duration-300 ${
          sticky
            ? 'rounded-full border border-neutral-200 bg-white px-3 py-2 shadow-md shadow-black/[0.04]'
            : 'border border-transparent bg-transparent py-2'
        }`}
      >
        {/* Brand */}
        <button
          type="button"
          onClick={() => onNavigate('landing')}
          className="flex cursor-pointer items-center gap-2.5 text-left"
        >
          <BrandMark />
          <span className="text-[16px] font-semibold tracking-tight text-[#030712]">
            SignBridge
          </span>
        </button>

        {/* Center Pill Track (Landing anchors OR Studio tab switcher) */}
        {page === 'landing' && (
          <nav className="hidden md:flex items-center rounded-full bg-neutral-100 p-1">
            <a
              href="#top"
              className="rounded-full bg-white px-4 py-1.5 text-sm font-medium text-[#030712] shadow-xs transition"
            >
              Home
            </a>
            <a
              href="#demo"
              className="rounded-full px-4 py-1.5 text-sm font-medium text-neutral-500 transition hover:bg-white hover:text-[#030712]"
            >
              Live Demo
            </a>
            <a
              href="#features"
              className="rounded-full px-4 py-1.5 text-sm font-medium text-neutral-500 transition hover:bg-white hover:text-[#030712]"
            >
              Features
            </a>
            <button
              type="button"
              onClick={() => onNavigate('studio')}
              className="cursor-pointer rounded-full px-4 py-1.5 text-sm font-medium text-neutral-500 transition hover:bg-white hover:text-[#030712]"
            >
              Studio
            </button>
          </nav>
        )}

        {page === 'studio' && onStudioTabChange && (
          <nav className="hidden md:flex items-center rounded-full bg-neutral-100 p-1">
            {(
              [
                ['live', 'Live Studio'],
                ['evaluation', 'Evaluation'],
                ['dataset', 'Dataset'],
              ] as [StudioTab, string][]
            ).map(([val, label]) => {
              const active = studioTab === val;
              return (
                <button
                  key={val}
                  type="button"
                  onClick={() => onStudioTabChange(val)}
                  className={`cursor-pointer rounded-full px-4 py-1.5 text-sm font-medium transition ${
                    active
                      ? 'bg-white text-[#030712] shadow-xs'
                      : 'text-neutral-500 hover:bg-white/70 hover:text-[#030712]'
                  }`}
                >
                  {label}
                </button>
              );
            })}
          </nav>
        )}

        {/* Right Actions */}
        <div className="flex items-center gap-2.5">
          {page === 'landing' && (
            <>
              {user ? (
                <>
                  <button
                    type="button"
                    onClick={onSignOut}
                    className="hidden sm:inline-flex h-10 cursor-pointer items-center rounded-full border border-neutral-200 bg-white px-4 text-sm font-medium text-neutral-700 transition hover:bg-neutral-50"
                  >
                    Sign out
                  </button>
                  <PillActionButton label="Open Studio" onClick={() => onNavigate('studio')} />
                </>
              ) : (
                <>
                  <button
                    type="button"
                    onClick={() => onNavigate('auth')}
                    className="hidden sm:inline-flex h-10 cursor-pointer items-center rounded-full border border-neutral-200 bg-white px-4 text-sm font-medium text-neutral-700 transition hover:bg-neutral-50"
                  >
                    Sign in
                  </button>
                  <PillActionButton label="Open Studio" onClick={() => onNavigate('studio')} />
                </>
              )}
            </>
          )}

          {page === 'auth' && (
            <button
              type="button"
              onClick={() => onNavigate('landing')}
              className="inline-flex h-10 cursor-pointer items-center rounded-full border border-neutral-200 bg-white px-4 text-sm font-medium text-neutral-700 transition hover:bg-neutral-50"
            >
              Back to Home
            </button>
          )}

          {page === 'studio' && (
            <>
              <div className="hidden sm:flex items-center gap-2 rounded-full border border-neutral-200 bg-white px-2.5 py-1">
                <Avatar name={user?.name ?? 'Guest'} size={20} status="online" />
                <span className="text-xs font-medium text-neutral-700">
                  {user?.name ?? 'Guest'}
                </span>
              </div>
              <button
                type="button"
                onClick={() => onNavigate('landing')}
                className="inline-flex h-9 cursor-pointer items-center rounded-full border border-neutral-200 bg-white px-3.5 text-xs font-medium text-neutral-700 transition hover:bg-neutral-50"
              >
                Home
              </button>
              <button
                type="button"
                onClick={() => {
                  onSignOut();
                  onNavigate('auth');
                }}
                className="inline-flex h-9 cursor-pointer items-center gap-1.5 rounded-full px-3 text-xs font-medium text-neutral-500 transition hover:bg-neutral-100 hover:text-neutral-900"
              >
                <LogOut className="h-3.5 w-3.5" />
                <span>{user ? 'Sign out' : 'Sign in'}</span>
              </button>
            </>
          )}
        </div>
      </div>
    </header>
  );
}
