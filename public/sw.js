const CACHE_NAME = 'otonet-workstation-v7';

const MODEL_JSON_PATHS = [
  '/models/mobilenetv2/model.json',
  '/models/otonet/model.json',
  '/models/densenet121/model.json'
];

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
  ...MODEL_JSON_PATHS
];

// Install: Pre-cache app shell, React build bundles (asset-manifest.json), and all model .bin shards on first load
self.addEventListener('install', (event) => {
  self.skipWaiting();
  event.waitUntil(
    caches.open(CACHE_NAME).then(async (cache) => {
      const urlsToCache = new Set(STATIC_ASSETS);

      // 1. Discover and pre-cache React JS & CSS bundles from asset-manifest.json
      try {
        const manifestRes = await fetch('/asset-manifest.json', { cache: 'no-store' });
        if (manifestRes.ok) {
          const manifest = await manifestRes.json();
          Object.values(manifest.files || {}).forEach((filePath) => {
            if (typeof filePath === 'string' && !filePath.endsWith('.map')) {
              urlsToCache.add(filePath);
            }
          });
        }
      } catch (err) {
        console.warn('[PWA SW] Could not fetch asset-manifest.json during install:', err.message);
      }

      // 2. Discover and pre-cache every .bin weight shard listed inside each model.json
      for (const modelJsonUrl of MODEL_JSON_PATHS) {
        try {
          const modelRes = await fetch(modelJsonUrl, { cache: 'no-store' });
          if (modelRes.ok) {
            const modelData = await modelRes.json();
            const baseDir = modelJsonUrl.substring(0, modelJsonUrl.lastIndexOf('/') + 1);
            (modelData.weightsManifest || []).forEach((group) => {
              (group.paths || []).forEach((shardFile) => {
                urlsToCache.add(baseDir + shardFile);
              });
            });
          }
        } catch (err) {
          console.warn(`[PWA SW] Could not inspect weights for ${modelJsonUrl}:`, err.message);
        }
      }

      // 3. Cache everything safely so one missing optional icon never breaks installation
      return Promise.allSettled(
        Array.from(urlsToCache).map((url) =>
          cache.add(url).catch((err) => {
            console.warn(`[PWA SW] Pre-cache skipped for ${url}:`, err.message);
          })
        )
      );
    })
  );
});

// Activate: Clean up old cache versions immediately and claim all open tabs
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

  // All other static assets, JS/CSS bundles, and model shards: Cache-first + background refresh
  event.respondWith(
    caches.match(event.request, { ignoreSearch: true }).then(async (cachedResponse) => {
      if (cachedResponse) {
        fetch(event.request)
          .then((networkResponse) => {
            if (networkResponse && networkResponse.status === 200) {
              caches.open(CACHE_NAME).then((cache) => {
                cache.put(event.request, networkResponse);
              });
            }
          })
          .catch(() => {});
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