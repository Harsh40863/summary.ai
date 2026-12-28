import crypto from 'node:crypto';
import { handleUpload } from '@vercel/blob/client';

const ALLOWED_CONTENT_TYPES = [
  'application/pdf',
  'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
  'application/vnd.openxmlformats-officedocument.presentationml.presentation',
  'text/plain',
  'image/jpeg',
  'image/png',
];

const MAX_UPLOAD_BYTES = 50 * 1024 * 1024; // 50 MB

function getCookie(cookieHeader, name) {
  if (!cookieHeader) return null;
  for (const part of cookieHeader.split(';')) {
    const [key, ...rest] = part.trim().split('=');
    if (key === name) {
      return decodeURIComponent(rest.join('='));
    }
  }
  return null;
}

function verifyHs256Jwt(token, secret) {
  const parts = token.split('.');
  if (parts.length !== 3) return null;

  const [headerB64, payloadB64, signatureB64] = parts;
  let header;
  let payload;
  try {
    header = JSON.parse(Buffer.from(headerB64, 'base64url').toString('utf8'));
    payload = JSON.parse(Buffer.from(payloadB64, 'base64url').toString('utf8'));
  } catch {
    return null;
  }

  if (header.alg !== 'HS256') return null;

  const expectedSig = crypto
    .createHmac('sha256', secret)
    .update(`${headerB64}.${payloadB64}`)
    .digest();
  const actualSig = Buffer.from(signatureB64, 'base64url');

  if (expectedSig.length !== actualSig.length) return null;
  if (!crypto.timingSafeEqual(expectedSig, actualSig)) return null;

  if (typeof payload.exp === 'number' && payload.exp * 1000 < Date.now()) {
    return null;
  }
  if (!payload.sub || typeof payload.sub !== 'string') {
    return null;
  }
  return payload.sub;
}

function getAuthenticatedUserEmail(request) {
  const jwtSecret = process.env.JWT_SECRET;
  const isProd = Boolean(process.env.VERCEL || process.env.VERCEL_ENV === 'production');
  if (!jwtSecret || (isProd && jwtSecret === 'secret')) {
    throw new Error('JWT_SECRET is not configured');
  }

  let token = getCookie(request.headers.get('cookie'), 'access_token');
  if (!token) {
    const authHeader = request.headers.get('authorization');
    if (authHeader && authHeader.startsWith('Bearer ')) {
      token = authHeader.slice(7).trim();
    }
  }
  if (!token) return null;

  return verifyHs256Jwt(token, jwtSecret || 'secret');
}

function userBlobPrefix(email) {
  const hash = crypto.createHash('sha256').update(email.toLowerCase()).digest('hex').slice(0, 16);
  return `uploads/${hash}/`;
}

export async function POST(request) {
  let body;
  try {
    body = await request.json();
  } catch {
    return Response.json({ error: 'Invalid JSON request body' }, { status: 400 });
  }

  try {
    const jsonResponse = await handleUpload({
      body,
      request,
      onBeforeGenerateToken: async (pathname) => {
        const userEmail = getAuthenticatedUserEmail(request);
        if (!userEmail) {
          throw new Error('Unauthorized');
        }

        const expectedPrefix = userBlobPrefix(userEmail);
        if (!pathname.startsWith(expectedPrefix)) {
          throw new Error('Invalid upload path');
        }

        return {
          allowedContentTypes: ALLOWED_CONTENT_TYPES,
          maximumSizeInBytes: MAX_UPLOAD_BYTES,
          addRandomSuffix: true,
          tokenPayload: JSON.stringify({ userEmail }),
        };
      },
      onUploadCompleted: async () => {
        // Ingestion into MongoDB and cleanup happen via POST /api/upload/from-blob.
      },
    });

    return Response.json(jsonResponse);
  } catch (error) {
    const message = error instanceof Error ? error.message : 'Upload token generation failed';
    const status = message === 'Unauthorized' ? 401 : 400;
    return Response.json({ error: message }, { status });
  }
}

export default {
  async fetch(request) {
    if (request.method === 'OPTIONS') {
      return new Response(null, { status: 204 });
    }
    if (request.method !== 'POST') {
      return Response.json({ error: 'Method not allowed' }, { status: 405 });
    }
    return POST(request);
  },
};
