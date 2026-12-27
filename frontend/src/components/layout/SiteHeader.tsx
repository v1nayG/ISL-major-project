import { ArrowRight, LogOut } from 'lucide-react';
import type { PageRoute, User } from '../../types';
import { Avatar } from '../ui/avatar';
import { Badge } from '../ui/badge';
import { Button } from '../ui/button';
import { SegmentedControl } from '../ui/segmented-control';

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
    <span className="inline-flex h-7 w-7 items-center justify-center rounded-full bg-neutral-900 text-white shrink-0">
      <svg width="15" height="15" viewBox="0 0 24 24" fill="none" aria-hidden="true">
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

/** Sticky pure-white header adapted from 21st.dev Header 3 (@shaban / Efferd). */
export function SiteHeader({
  page,
  user,
  studioTab = 'live',
  onStudioTabChange,
  onNavigate,
  onSignOut,
}: SiteHeaderProps) {
  return (
    <header className="sticky top-0 z-40 w-full border-b border-neutral-200 bg-white">
      <nav className="mx-auto flex h-14 max-w-6xl items-center justify-between gap-4 px-4 sm:px-6">
        <div className="flex items-center gap-6">
          <button
            type="button"
            onClick={() => onNavigate('landing')}
            className="flex items-center gap-2.5 rounded-md px-1.5 py-1 text-left transition-colors hover:bg-neutral-100"
          >
            <BrandMark />
            <span className="text-[15px] font-semibold tracking-tight text-neutral-950">
              SignBridge
            </span>
          </button>

          {page === 'landing' && (
            <div className="hidden md:flex items-center gap-1">
              <a
                href="#demo"
                className="rounded-md px-3 py-1.5 text-sm font-medium text-neutral-600 transition-colors hover:bg-neutral-100 hover:text-neutral-950"
              >
                Live Demo
              </a>
              <a
                href="#benchmarks"
                className="rounded-md px-3 py-1.5 text-sm font-medium text-neutral-600 transition-colors hover:bg-neutral-100 hover:text-neutral-950"
              >
                Models
              </a>
              <a
                href="#pipeline"
                className="rounded-md px-3 py-1.5 text-sm font-medium text-neutral-600 transition-colors hover:bg-neutral-100 hover:text-neutral-950"
              >
                Pipeline
              </a>
            </div>
          )}

          {page === 'studio' && onStudioTabChange && (
            <div className="hidden sm:block">
              <SegmentedControl<StudioTab>
                variant="tray"
                size="sm"
                kind="tabs"
                aria-label="Studio workspace views"
                value={studioTab}
                onChange={onStudioTabChange}
                options={[
                  { value: 'live', label: 'Live Studio' },
                  { value: 'evaluation', label: 'Evaluation' },
                  { value: 'dataset', label: 'Dataset' },
                ]}
              />
            </div>
          )}
        </div>

        <div className="flex items-center gap-2">
          {page === 'landing' && (
            <>
              {user ? (
                <>
                  <span className="hidden sm:inline-flex items-center gap-2 pr-1 text-xs text-neutral-500">
                    <Avatar name={user.name} size={24} />
                    <span>{user.name}</span>
                  </span>
                  <Button variant="secondary" size="md" onClick={onSignOut}>
                    Sign out
                  </Button>
                  <Button
                    variant="primary"
                    size="md"
                    iconRight={<ArrowRight className="h-3.5 w-3.5" />}
                    onClick={() => onNavigate('studio')}
                  >
                    Open Studio
                  </Button>
                </>
              ) : (
                <>
                  <Button variant="secondary" size="md" onClick={() => onNavigate('auth')}>
                    Sign in
                  </Button>
                  <Button
                    variant="primary"
                    size="md"
                    iconRight={<ArrowRight className="h-3.5 w-3.5" />}
                    onClick={() => onNavigate('studio')}
                  >
                    Open Studio
                  </Button>
                </>
              )}
            </>
          )}

          {page === 'auth' && (
            <Button variant="secondary" size="md" onClick={() => onNavigate('landing')}>
              Back to Home
            </Button>
          )}

          {page === 'studio' && (
            <>
              <Badge tone="neutral" size="md" className="hidden md:inline-flex">
                6 Voice Languages
              </Badge>
              <div className="flex items-center gap-2 rounded-md border border-neutral-200 bg-white px-2 py-1">
                <Avatar name={user?.name ?? 'Guest'} size={20} status="online" />
                <span className="text-xs font-medium text-neutral-700">
                  {user?.name ?? 'Guest'}
                </span>
              </div>
              <Button variant="secondary" size="sm" onClick={() => onNavigate('landing')}>
                Home
              </Button>
              <Button
                variant="ghost"
                size="sm"
                icon={<LogOut className="h-3.5 w-3.5" />}
                onClick={() => {
                  onSignOut();
                  onNavigate('auth');
                }}
              >
                {user ? 'Sign out' : 'Sign in'}
              </Button>
            </>
          )}
        </div>
      </nav>
    </header>
  );
}
