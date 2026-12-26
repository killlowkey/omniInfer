// Node module hooks: resolve extensionless TS/TSX imports and transpile on the fly with esbuild.
import { registerHooks } from 'node:module'
import { existsSync, readFileSync, statSync } from 'node:fs'
import { fileURLToPath, pathToFileURL } from 'node:url'
import path from 'node:path'
import { transformSync } from 'esbuild'

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..')

function isFile(p) {
  try {
    return statSync(p).isFile()
  } catch {
    return false
  }
}

function tryFile(base) {
  const candidates = [
    base,
    `${base}.tsx`,
    `${base}.ts`,
    `${base}.jsx`,
    `${base}.js`,
    path.join(base, 'index.tsx'),
    path.join(base, 'index.ts'),
  ]
  for (const c of candidates) {
    if (isFile(c)) return c
  }
  return null
}

registerHooks({
  resolve(specifier, context, nextResolve) {
    if (
      (specifier.startsWith('./') || specifier.startsWith('../')) &&
      context.parentURL?.startsWith('file:')
    ) {
      const parentDir = path.dirname(fileURLToPath(context.parentURL))
      const hit = tryFile(path.resolve(parentDir, specifier))
      if (hit) return { url: pathToFileURL(hit).href, shortCircuit: true }
    }
    return nextResolve(specifier, context)
  },
  load(url, context, nextLoad) {
    if (url.startsWith('file:') && /\.(tsx|ts)$/.test(url)) {
      const file = fileURLToPath(url)
      if (file.startsWith(ROOT) && !file.includes(`${path.sep}node_modules${path.sep}`)) {
        const source = readFileSync(file, 'utf8')
        const out = transformSync(source, {
          loader: file.endsWith('.tsx') ? 'tsx' : 'ts',
          format: 'esm',
          target: 'es2022',
          jsx: 'automatic',
          sourcefile: file,
          sourcemap: 'inline',
        })
        return { format: 'module', source: out.code, shortCircuit: true }
      }
    }
    return nextLoad(url, context)
  },
})
