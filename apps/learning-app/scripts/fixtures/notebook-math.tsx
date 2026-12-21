import { Suspense } from 'react'
import { createRoot } from 'react-dom/client'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'

// host ごとに CSS の読み込み順を変えるため動的 import する。viewer-first は viewer の CSS を先に読む
const host = new URLSearchParams(location.search).get('host')
const loadHostCss = () =>
  host === 'plain' ? import('./notebook-math-plain-host.css') : import('../../src/index.css')
if (host === 'viewer-first') await import('@quri/material-viewer')
await loadHostCss()
const { NotebookViewer } = await import('@quri/material-viewer')

const queryClient = new QueryClient()

createRoot(document.getElementById('root')!).render(
  <QueryClientProvider client={queryClient}>
    <div className="h-screen">
      <Suspense fallback={null}>
        <NotebookViewer url={new URL('./notebook-math.ipynb', import.meta.url).href} />
      </Suspense>
    </div>
  </QueryClientProvider>
)
