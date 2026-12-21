import { defineConfig } from 'vite';

const target = process.env.GRADFLOW_API_TARGET || 'http://127.0.0.1:8080';
export default defineConfig({
  server: { proxy: { '/api': { target, ws: true } } },
  preview: { proxy: { '/api': { target, ws: true } } }
});
