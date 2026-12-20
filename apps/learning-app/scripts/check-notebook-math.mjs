import assert from 'node:assert/strict'
import path from 'node:path'
import { createServer } from 'vite'
import { mkdir, writeFile } from 'node:fs/promises'
import { fileURLToPath } from 'node:url'
import { chromium } from 'playwright-core'

const appRoot = fileURLToPath(new URL('..', import.meta.url))
const server = await createServer({
  configFile: path.join(appRoot, 'vite.config.ts'),
  root: appRoot,
  server: { host: '127.0.0.1', port: 0 },
})
let browser
const launchBrowser = () =>
  chromium.launch(
    process.env.CHROMIUM_EXECUTABLE_PATH
      ? { executablePath: process.env.CHROMIUM_EXECUTABLE_PATH }
      : {}
  )
// app はチャットも持つ実アプリ、plain は数式の CSS を @quri/ui/math からだけ読むアプリ、viewer-first は
// viewer の CSS を実アプリの CSS より先に読むアプリ。どれでも数式が 1 回だけ、同じ見た目で見える必要がある
const HOSTS = ['app', 'plain', 'viewer-first']
const WIDTHS = [320, 390, 1280]

/**
 * 画面の中で、数式ごとに HTML 版と MathML 版の大きさ、横スクロールの可否、祖先要素のはみ出しと、
 * 別行立ての数式の下の余白を測る。
 */
const measureMath = () => {
  const box = (element) => {
    const rect = element.getBoundingClientRect()
    return { width: rect.width, height: rect.height }
  }
  // 複数の数式が同じ祖先を持つので、要素ごとに 1 回だけ数える
  const overflowingAncestors = new Map()
  const formulas = [...document.querySelectorAll('.ipynb-renderer-root .katex')].map((formula) => {
    const displayFormula = formula.closest('.katex-display')
    // 横スクロールする要素は、別行立てなら .katex-display、インラインなら .katex-html
    const scroller = displayFormula ?? formula.querySelector('.katex-html')
    const scrollWidth = scroller.scrollWidth
    const clientWidth = scroller.clientWidth
    // 横スクロールの可否を測るため末尾へ動かす。測り終えたら戻す
    scroller.scrollLeft = scrollWidth
    const scrolled = scroller.scrollLeft
    scroller.scrollLeft = 0
    for (
      let element = (displayFormula ?? formula).parentElement;
      element && element !== document.documentElement;
      element = element.parentElement
    ) {
      if (element.scrollWidth > element.clientWidth + 1)
        overflowingAncestors.set(element, {
          tag: element.tagName,
          className: String(element.className),
          scrollWidth: element.scrollWidth,
          clientWidth: element.clientWidth,
        })
    }
    return {
      display: Boolean(displayFormula),
      html: box(formula.querySelector('.katex-html')),
      mathml: box(formula.querySelector('.katex-mathml')),
      scrollWidth,
      clientWidth,
      scrolled,
    }
  })
  const displayElement = document.querySelector('.ipynb-renderer-root .katex-display')
  return {
    host: new URLSearchParams(location.search).get('host'),
    width: innerWidth,
    pageWidth: document.documentElement.scrollWidth,
    displayMarginBottom: displayElement
      ? parseFloat(getComputedStyle(displayElement).marginBottom)
      : 0,
    formulas,
    overflowingAncestors: [...overflowingAncestors.values()],
  }
}

const overflows = (formula) => formula.scrollWidth > formula.clientWidth + 1

const errors = []
try {
  browser = await launchBrowser()
  await server.listen()
  const baseUrl = server.resolvedUrls.local[0]
  const evidenceDir = process.env.NOTEBOOK_MATH_EVIDENCE_DIR
  if (evidenceDir) await mkdir(evidenceDir, { recursive: true })
  /** アプリと幅の組ごとに別のページを開いて測る。 */
  const measureAt = async ({ host, width }) => {
    const page = await browser.newPage({ viewport: { width, height: 844 } })
    page.on('pageerror', (error) => errors.push(`${host} ${width}px: ${error.message}`))
    await page.goto(`${baseUrl}scripts/fixtures/notebook-math.html?host=${host}`, {
      waitUntil: 'domcontentloaded',
      timeout: 90_000,
    })
    await page
      .locator('.ipynb-renderer-root .katex')
      .first()
      .waitFor({ state: 'attached', timeout: 90_000 })
    await page.evaluate(() => document.fonts.ready)
    const result = await page.evaluate(measureMath)
    if (evidenceDir)
      await page.screenshot({
        path: `${evidenceDir}/notebook-math-${host}-${width}.png`,
        fullPage: true,
      })
    await page.close()
    return result
  }
  const results = await Promise.all(
    HOSTS.flatMap((host) => WIDTHS.map((width) => measureAt({ host, width })))
  )
  // 検証で落ちても測った値が残るよう、検証の前に書き出す
  if (evidenceDir)
    await writeFile(`${evidenceDir}/measurements.json`, JSON.stringify(results, null, 2))

  for (const result of results) {
    const { width } = result
    const label = `${result.host} ${width}px`
    assert.equal(result.formulas.length, 5, `${label}: 数式が 5 個描画されていない`)
    const displayFormulas = result.formulas.filter((formula) => formula.display)
    assert.equal(displayFormulas.length, 1, `${label}: 別行立ての数式が 1 個描画されていない`)
    // Tailwind の初期化 CSS が KaTeX の指定に勝つと余白が 0 になる。
    // 上の余白は viewer 自身の CSS も付けるので、下の余白で確かめる
    assert(result.displayMarginBottom > 0, `${label}: 別行立ての数式の下の余白が消えた`)
    for (const formula of result.formulas) {
      assert(formula.html.width > 0 && formula.html.height > 0, `${label}: 数式が表示されない`)
      assert(
        formula.mathml.width <= 1 && formula.mathml.height <= 1,
        `${label}: 数式が二重に表示された`
      )
      if (overflows(formula))
        assert(formula.scrolled > 0, `${label}: 長い数式を横スクロールできない`)
    }
    assert(result.pageWidth <= width + 1, `${label}: ページが横にはみ出した`)
    assert.deepEqual(
      result.overflowingAncestors,
      [],
      `${label}: 長い数式が教材の表示領域を横に押し広げた`
    )
    // 狭い幅では折り返せない長い式 1 個だけが収まらない。0 個だと横スクロールを確かめないまま
    // 通ってしまい、2 個以上なら短い数式まで横スクロール可能になっていて、スクロールバーを
    // 常に表示する環境で数式の下にバーが出る
    const scrollableInlineFormulas = result.formulas.filter(
      (formula) => !formula.display && overflows(formula)
    )
    assert.equal(
      scrollableInlineFormulas.length,
      width < 400 ? 1 : 0,
      `${label}: 横スクロール可能なインライン数式の個数が想定と違う`
    )
    // 狭い幅で数式が収まると、横スクロールを確かめないまま通ってしまう
    if (width < 400)
      assert(
        displayFormulas.every(overflows),
        `${label}: 長い数式が表示幅に収まり、横スクロールを確かめられない`
      )
  }
  assert.deepEqual(errors, [], 'ブラウザに実行時エラーがない')
  console.log(JSON.stringify(results, null, 2))
} finally {
  try {
    await browser?.close()
  } finally {
    await server.close()
  }
}
