import react from '@vitejs/plugin-react'
import { defineConfig } from 'vitest/config'

// Unit tests run in jsdom because the API client reads localStorage and
// window.location. Component tests (P8.1) share this config.
export default defineConfig({
  plugins: [react()],
  test: {
    environment: 'jsdom',
    include: ['src/**/*.test.{ts,tsx}'],
    restoreMocks: true,
  },
})
