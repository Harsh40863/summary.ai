import { createContext, useState, useCallback, useRef } from 'react';
import { upload as uploadToBlob } from '@vercel/blob/client';
import api from '../utils/api';

// Stay comfortably under Vercel Functions' 4.5 MB request body limit.
const DIRECT_UPLOAD_LIMIT_BYTES = 4 * 1024 * 1024; // 4 MB

async function getUserBlobPrefix(email) {
  const data = new TextEncoder().encode((email || '').toLowerCase());
  const hashBuffer = await window.crypto.subtle.digest('SHA-256', data);
  const hashHex = Array.from(new Uint8Array(hashBuffer))
    .map((b) => b.toString(16).padStart(2, '0'))
    .join('')
    .slice(0, 16);
  return `uploads/${hashHex}/`;
}

function sanitizeFilename(name) {
  return name.replace(/[^a-zA-Z0-9._-]/g, '_');
}

export const DocumentContext = createContext(null);

export const DocumentProvider = ({ children }) => {
  const [documents, setDocuments] = useState([]);
  const [loadingDocs, setLoadingDocs] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [uploadMsg, setUploadMsg] = useState('');
  const [deletingId, setDeletingId] = useState(null);
  const [error, setError] = useState('');
  const [languages, setLanguages] = useState({});

  const languagesFetchedRef = useRef(false);

  const fetchDocuments = useCallback(async () => {
    setLoadingDocs(true);
    try {
      const res = await api.get('/api/documents');
      setDocuments(res.data.documents || []);
    } catch (err) {
      console.error('Failed to fetch documents:', err);
    } finally {
      setLoadingDocs(false);
    }
  }, []);

  const fetchLanguages = useCallback(async () => {
    // Cache check to avoid redundant network calls
    if (languagesFetchedRef.current && Object.keys(languages).length > 0) return;
    try {
      const res = await api.get('/api/languages');
      setLanguages(res.data.languages || {});
      languagesFetchedRef.current = true;
    } catch (err) {
      console.error('Failed to fetch languages:', err);
    }
  }, [languages]);

  const uploadFiles = useCallback(async (files) => {
    if (!files || files.length === 0) return { success: false };
    setUploading(true);
    setUploadMsg('');
    setError('');

    const fileList = Array.from(files);
    const directFiles = [];
    const blobFiles = [];
    let directBytes = 0;

    for (const file of fileList) {
      if (file.size <= DIRECT_UPLOAD_LIMIT_BYTES && directBytes + file.size <= DIRECT_UPLOAD_LIMIT_BYTES) {
        directFiles.push(file);
        directBytes += file.size;
      } else {
        blobFiles.push(file);
      }
    }

    try {
      const messages = [];
      let anySuccess = false;

      if (directFiles.length > 0) {
        const formData = new FormData();
        for (const file of directFiles) {
          formData.append('files', file);
        }
        const res = await api.post('/api/upload', formData, {
          headers: { 'Content-Type': 'multipart/form-data' },
        });
        anySuccess = anySuccess || Boolean(res.data.success);
        if (res.data.message) messages.push(res.data.message);
      }

      if (blobFiles.length > 0) {
        const meRes = await api.get('/auth/me');
        const prefix = await getUserBlobPrefix(meRes.data?.email);
        const token = localStorage.getItem('hackindia_token');
        const uploadedBlobItems = [];

        for (const file of blobFiles) {
          const safeName = sanitizeFilename(file.name);
          const blob = await uploadToBlob(`${prefix}${safeName}`, file, {
            access: 'private',
            handleUploadUrl: '/api/blob/upload',
            ...(token ? { headers: { Authorization: `Bearer ${token}` } } : {}),
          });
          uploadedBlobItems.push({
            blob_pathname: blob.pathname,
            filename: file.name,
          });
        }

        const res = await api.post('/api/upload/from-blob', {
          files: uploadedBlobItems,
        });
        anySuccess = anySuccess || Boolean(res.data.success);
        if (res.data.message) messages.push(res.data.message);
      }

      const msg = messages.join(' ') || 'Files uploaded successfully!';
      setUploadMsg(msg);
      await fetchDocuments();
      return { success: anySuccess, message: msg };
    } catch (err) {
      const errMsg = err.response?.data?.detail || err.message || 'Upload failed. Please try again.';
      setError(errMsg);
      return { success: false, error: errMsg };
    } finally {
      setUploading(false);
    }
  }, [fetchDocuments]);

  // Optimistic Document Deletion — Zero UI Delay
  const deleteDocument = useCallback(async (docId) => {
    setDeletingId(docId);
    setError('');

    // Snapshot current state for rollback if deletion fails
    let previousDocs;
    setDocuments((prev) => {
      previousDocs = prev;
      return prev.filter((doc) => doc.id !== docId);
    });

    try {
      await api.delete(`/api/documents/${docId}`);
      setDeletingId(null);
      return { success: true };
    } catch (err) {
      console.error('Failed to delete document, rolling back optimistic update:', err);
      // Rollback to previous state
      if (previousDocs) {
        setDocuments(previousDocs);
      }
      setError(err.response?.data?.detail || 'Failed to delete document. Please try again.');
      setDeletingId(null);
      return { success: false, error: err };
    }
  }, []);

  const clearMessages = useCallback(() => {
    setUploadMsg('');
    setError('');
  }, []);

  const value = {
    documents,
    loadingDocs,
    uploading,
    uploadMsg,
    deletingId,
    error,
    languages,
    fetchDocuments,
    fetchLanguages,
    uploadFiles,
    deleteDocument,
    clearMessages,
  };

  return (
    <DocumentContext.Provider value={value}>
      {children}
    </DocumentContext.Provider>
  );
};
