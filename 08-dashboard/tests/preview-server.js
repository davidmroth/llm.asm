// Serves local dashboard assets and forwards data requests to the live dashboard.
const fs = require('node:fs');
const http = require('node:http');
const path = require('node:path');

const PUBLIC = process.env.ASSET_DIR || path.join(__dirname, '..', 'public');
const UPSTREAM = process.env.UPSTREAM || 'http://ai.home.arpa:8081';
const PORT = Number(process.env.PORT || 18081);
const TYPES = {
  '.html': 'text/html; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.svg': 'image/svg+xml'
};

function sendFile(res, file) {
  fs.readFile(path.join(PUBLIC, file), (err, body) => {
    if (err) {
      res.writeHead(404).end('not found');
      return;
    }
    res.writeHead(200, {'content-type': TYPES[path.extname(file)] || 'application/octet-stream'});
    res.end(body);
  });
}

function proxy(req, res) {
  const target = new URL(req.url, UPSTREAM);
  const upstream = http.request(target, {method: req.method, headers: {...req.headers, host: target.host}}, incoming => {
    res.writeHead(incoming.statusCode || 502, incoming.headers);
    incoming.pipe(res);
  });
  upstream.on('error', error => {
    res.writeHead(502).end(error.message);
  });
  req.pipe(upstream);
}

http.createServer((req, res) => {
  const {pathname} = new URL(req.url, 'http://127.0.0.1');
  if (pathname.startsWith('/dashboard/data') || pathname.startsWith('/dashboard/metrics')) {
    proxy(req, res);
    return;
  }
  if (pathname === '/dashboard' || pathname === '/dashboard/requests') {
    sendFile(res, 'dashboard.html');
    return;
  }
  if (pathname === '/favicon.svg') {
    sendFile(res, 'favicon.svg');
    return;
  }
  sendFile(res, pathname.replace(/^\/dashboard\//, ''));
}).listen(PORT, '0.0.0.0', () => {
  console.log(`preview http://127.0.0.1:${PORT}/dashboard/requests`);
});
