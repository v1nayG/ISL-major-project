import { useEffect, useState } from 'react';
import { SiteFooter } from './components/layout/SiteFooter';
import { SiteHeader, type StudioTab } from './components/layout/SiteHeader';
import { fetchOverview } from './lib/api';
import { AuthPage } from './pages/AuthPage';
import { LandingPage } from './pages/LandingPage';
import { StudioPage } from './pages/StudioPage';
import type { OverviewData, PageRoute, User } from './types';

function routeFromPath(pathname: string): PageRoute {
  if (pathname.startsWith('/auth')) return 'auth';
  if (pathname.startsWith('/studio')) return 'studio';
  return 'landing';
}

export function App() {
  const [page, setPage] = useState<PageRoute>(() => routeFromPath(window.location.pathname));
  const [studioTab, setStudioTab] = useState<StudioTab>('live');
  const [user, setUser] = useState<User | null>(() => {
    try {
      const saved = localStorage.getItem('signbridge_user');
      return saved ? JSON.parse(saved) : null;
    } catch {
      return null;
    }
  });
  const [overview, setOverview] = useState<OverviewData | null>(null);

  useEffect(() => {
    fetchOverview().then(setOverview).catch(() => {});
  }, []);

  useEffect(() => {
    const onPop = () => setPage(routeFromPath(window.location.pathname));
    window.addEventListener('popstate', onPop);
    return () => window.removeEventListener('popstate', onPop);
  }, []);

  const navigate = (next: PageRoute) => {
    setPage(next);
    const path = next === 'landing' ? '/' : `/${next}`;
    if (window.location.pathname !== path) {
      window.history.pushState(null, '', path);
    }
    window.scrollTo({ top: 0, behavior: 'instant' });
  };

  const handleAuthSuccess = (authed: User) => {
    setUser(authed);
    try {
      localStorage.setItem('signbridge_user', JSON.stringify(authed));
    } catch {
      // ignore storage errors
    }
  };

  const handleSignOut = () => {
    setUser(null);
    try {
      localStorage.removeItem('signbridge_user');
    } catch {
      // ignore storage errors
    }
  };

  return (
    <div className="flex min-h-dvh flex-col bg-white text-neutral-900">
      <SiteHeader
        page={page}
        user={user}
        studioTab={studioTab}
        onStudioTabChange={setStudioTab}
        onNavigate={navigate}
        onSignOut={handleSignOut}
      />

      <div className="flex-1">
        {page === 'landing' && (
          <LandingPage overview={overview} onNavigate={navigate} />
        )}
        {page === 'auth' && (
          <AuthPage
            overview={overview}
            onAuthSuccess={handleAuthSuccess}
            onNavigate={navigate}
          />
        )}
        {page === 'studio' && (
          <StudioPage
            overview={overview}
            activeTab={studioTab}
            onTabChange={setStudioTab}
          />
        )}
      </div>

      {page === 'landing' && <SiteFooter onNavigate={navigate} />}
    </div>
  );
}

export default App;
