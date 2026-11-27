const CACHE_NAME = 'otonet-workstation-v6';

const STATIC_ASSETS = [
  '/',
  '/index.html',
  '/manifest.json',
  '/favicon.ico',
  '/logo192.png',
  '/logo192-maskable.png',
  '/logo512.png',
  '/logo512-maskable.png',
  '/screenshot-desktop.png',
  '/screenshot-mobile.png',
  '/models/mobilenetv2/model.json',
  '/models/otonet/model.json',
  '/models/densenet121/model.json'
];

// Install: Cache initial shell and local neural network graphs
self.addEventListener('install', (event) => {
  self.skipWaiting();
  event.waitUntil(
    caches.open(CACHE_NAME).then((cache) => {
      // Use individual caching to prevent one missing file from breaking installation
      return Promise.allSettled(
        STATIC_ASSETS.map((url) =>
          cache.add(url).catch((err) => {
            console.warn(`[PWA SW] Pre-cache skipped for ${url}:`, err.message);
          })
        )
      );
    })
  );
});

// Activate: Clean up old cache versions immediately and claim clients
self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches
      .keys()
      .then((cacheNames) => {
        return Promise.all(
          cacheNames
            .filter((name) => name !== CACHE_NAME)
            .map((name) => caches.delete(name))
        );
      })
      .then(() => self.clients.claim())
  );
});

// Fetch: Network-first for FastAPI backend & dev tools, Cache-first for models and assets
self.addEventListener('fetch', (event) => {
  const url = new URL(event.request.url);

  // Bypass service worker cache for FastAPI backend endpoints, WebSockets, or dev server HMR
  if (
    url.port === '8000' ||
    url.pathname.includes('/check_gatekeeper') ||
    url.pathname.includes('/generate_gradcam') ||
    url.pathname.includes('/extract_frames') ||
    url.pathname.includes('/preprocess_image') ||
    url.pathname.includes('hot-update') ||
    url.pathname.includes('sockjs-node') ||
    url.pathname.includes('ws') ||
    url.protocol.startsWith('ws')
  ) {
    return;
  }

  // Only handle GET requests
  if (event.request.method !== 'GET') {
    return;
  }

  // Cache Google Fonts when online, return clean empty response when offline so no console errors appear
  if (url.hostname.includes('fonts.googleapis.com') || url.hostname.includes('fonts.gstatic.com')) {
    event.respondWith(
      caches.match(event.request).then((cached) => {
        if (cached) return cached;
        return fetch(event.request)
          .then((res) => {
            if (res && res.status === 200) {
              const copy = res.clone();
              caches.open(CACHE_NAME).then((cache) => cache.put(event.request, copy));
            }
            return res;
          })
          .catch(() => {
            const isCss = event.request.url.includes('css');
            return new Response(isCss ? '' : null, {
              status: 200,
              headers: { 'Content-Type': isCss ? 'text/css' : 'font/woff2' }
            });
          });
      })
    );
    return;
  }

  // Cache manifest when online, serve cached copy when offline
  if (url.pathname.endsWith('manifest.json')) {
    event.respondWith(
      fetch(event.request)
        .then((networkResponse) => {
          if (networkResponse && networkResponse.status === 200) {
            const responseToCache = networkResponse.clone();
            caches.open(CACHE_NAME).then((cache) => {
              cache.put(event.request, responseToCache);
            });
          }
          return networkResponse;
        })
        .catch(async () => {
          const cachedManifest = await caches.match(event.request);
          return (
            cachedManifest ||
            new Response('{}', {
              status: 200,
              headers: { 'Content-Type': 'application/json' }
            })
          );
        })
    );
    return;
  }

  // Page navigations: try network first, fallback to cached index.html when offline
  if (event.request.mode === 'navigate') {
    event.respondWith(
      fetch(event.request)
        .then((networkResponse) => {
          if (networkResponse && networkResponse.status === 200) {
            const responseToCache = networkResponse.clone();
            caches.open(CACHE_NAME).then((cache) => {
              cache.put('/index.html', responseToCache);
            });
          }
          return networkResponse;
        })
        .catch(async () => {
          const cachedIndex = await caches.match('/index.html');
          return (
            cachedIndex ||
            (await caches.match('/')) ||
            new Response('Offline — please reconnect once to cache the workstation.', {
              status: 503,
              headers: { 'Content-Type': 'text/plain' }
            })
          );
        })
    );
    return;
  }

  event.respondWith(
    caches.match(event.request).then(async (cachedResponse) => {
      if (cachedResponse) {
        // Stale-while-revalidate for cached assets
        fetch(event.request)
          .then((networkResponse) => {
            if (networkResponse && networkResponse.status === 200) {
              caches.open(CACHE_NAME).then((cache) => {
                cache.put(event.request, networkResponse);
              });
            }
          })
          .catch(() => {
            /* offline fallback */
          });
        return cachedResponse;
      }

      try {
        const networkResponse = await fetch(event.request);
        if (
          networkResponse &&
          networkResponse.status === 200 &&
          (networkResponse.type === 'basic' || networkResponse.type === 'cors')
        ) {
          const responseToCache = networkResponse.clone();
          caches.open(CACHE_NAME).then((cache) => {
            cache.put(event.request, responseToCache);
          });
        }
        return networkResponse;
      } catch {
        // Always return a valid Response object so Chrome never throws a Response conversion error
        if (event.request.headers.get('accept')?.includes('text/html')) {
          return (
            (await caches.match('/index.html')) ||
            new Response('Offline', { status: 503 })
          );
        }
        return new Response('', { status: 504, statusText: 'Offline' });
      }
    })
  );
});