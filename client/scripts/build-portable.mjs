/**
 * Build the Windows client as **one portable .exe**: no installer, no admin rights, nothing
 * written outside the user's profile.
 *
 *   npm run package:portable
 *
 * That is the right shape for this app rather than a tidier default. The person who needs it is
 * about to sit an interview on a laptop they may not administer, and an NSIS installer asks for
 * a UAC prompt, leaves an uninstall entry, and is one more thing to do under time pressure. The
 * portable target is a self-extracting exe that unpacks to `%TEMP%` and runs; copy it to a USB
 * stick and it works.
 *
 * What it still writes, because it has to: `%APPDATA%\\meeting-support\\client.json` -- the
 * server URL, the system prompt and the bearer token (encrypted through DPAPI; see
 * `src/main/store.ts`). "Portable" here means no install, not no trace. Sign out before you
 * hand the machine back.
 *
 * **It cross-builds.** electron-builder ships a Linux/macOS `makensis`, so this produces the
 * Windows exe from any host -- which is how it is tested, on a headless Linux box. The one thing
 * a non-Windows host cannot do is *sign* it; see `notePlatform` below.
 *
 * Flags:
 *   --max-compression   measured at 0.4% off a 95 MB exe, for a much slower build. Almost all
 *                       of the size is Electron's own binaries, which do not compress further,
 *                       so this is not the lever it sounds like -- it is here for the case
 *                       where a release is pushed over a slow link and every megabyte counts.
 *   --skip-build        package whatever is already in `out/` (for iterating on packaging)
 */

import { spawn } from 'node:child_process'
import { existsSync, readFileSync, readdirSync, statSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { parseArgs } from 'node:util'

const client = resolve(dirname(fileURLToPath(import.meta.url)), '..')
const { values } = parseArgs({
  options: {
    'max-compression': { type: 'boolean', default: false },
    'skip-build': { type: 'boolean', default: false },
  },
})

const say = (...parts) => console.log('·', ...parts)

function die(why, ...advice) {
  console.error(`\n✗ ${why}`)
  for (const line of advice) console.error(`  ${line}`)
  process.exit(1)
}

/** `npm` is `npm.cmd` on Windows, and `spawn` without a shell will not find the former. */
const npm = process.platform === 'win32' ? 'npm.cmd' : 'npm'

function run(command, args) {
  return new Promise((done) => {
    const child = spawn(command, args, { cwd: client, stdio: 'inherit', shell: process.platform === 'win32' })
    child.on('close', (code) => done(code ?? 1))
    child.on('error', (cause) => {
      console.error(cause.message)
      done(1)
    })
  })
}

/** Resolved rather than shelled out to, so this works the same on every platform. */
function electronBuilder() {
  const bin = join(client, 'node_modules', '.bin', process.platform === 'win32' ? 'electron-builder.cmd' : 'electron-builder')
  if (!existsSync(bin)) {
    die('electron-builder is not installed', 'run `npm install` in client/ first')
  }
  return bin
}

/**
 * Say what a non-Windows host cannot do, which is sign the thing.
 *
 * Not a refusal: electron-builder bundles a native `makensis` for Linux and macOS, so the exe
 * itself cross-builds from anywhere. Authenticode signing is the part that needs Windows (or
 * `osslsigncode` and a certificate), and an unsigned exe is not a broken one -- it is one that
 * Windows SmartScreen puts a "Windows protected your PC / unknown publisher" dialog in front
 * of. Worth knowing before handing the file to somebody else, and worth not discovering at the
 * moment they try to run it.
 */
function notePlatform() {
  if (process.platform === 'win32') return
  say(`cross-building from ${process.platform}: the exe will be unsigned`)
  say('  Windows will warn about an unknown publisher. Sign it on Windows to avoid that.')
}

function artifact() {
  const out = join(client, 'dist')
  if (!existsSync(out)) return null
  const candidates = readdirSync(out)
    .filter((name) => name.endsWith('.exe'))
    .map((name) => ({ name, path: join(out, name), stat: statSync(join(out, name)) }))
    .sort((a, b) => b.stat.mtimeMs - a.stat.mtimeMs)
  return candidates[0] ?? null
}

async function main() {
  const { version } = JSON.parse(readFileSync(join(client, 'package.json'), 'utf8'))
  say(`meeting-support client ${version} -> one portable .exe (x64)`)
  notePlatform()

  if (values['skip-build']) {
    if (!existsSync(join(client, 'out', 'main', 'index.js'))) {
      die('--skip-build was given but out/ is empty', 'run `npm run build` first, or drop the flag')
    }
    say('skipping the bundle build; packaging what is in out/')
  } else {
    // Typecheck and bundle main, preload and renderer. `npm run build` rather than calling
    // electron-vite directly, so this cannot drift from what CI and `make lint` run.
    say('building the bundles (tsc + electron-vite)')
    if ((await run(npm, ['run', 'build'])) !== 0) die('the bundle build failed')
  }

  // `--win portable` is explicit even though package.json already says so: this script has one
  // job, and a config edit should not be able to turn it into an NSIS installer silently.
  // `--publish never` because electron-builder will otherwise try to publish from a tagged CI
  // build, which is not what a local package command should do.
  const args = ['--win', 'portable', '--x64', '--publish', 'never']
  if (values['max-compression']) args.push('--config.compression=maximum')

  say(`packaging${values['max-compression'] ? ' with maximum compression' : ''}`)
  // Electron's Windows binary (~100 MB) is downloaded on the first run and cached in
  // ~/.cache/electron thereafter, so a cold build is slow and a warm one is not.
  if ((await run(electronBuilder(), args)) !== 0) {
    die(
      'electron-builder failed',
      'The first run downloads Electron (~100 MB) and the NSIS toolchain; if it stopped there,',
      'check the network or a proxy and re-run -- both are cached afterwards.',
      ...(process.platform === 'win32'
        ? []
        : [
            '',
            'If the cross-build itself is the problem, build on Windows, or in the image that',
            'carries the full toolchain:',
            '  docker run --rm -v "$PWD":/project electronuserland/builder:wine \\',
            '    /bin/bash -c "npm install && npm run package:portable"',
          ]),
    )
  }

  const built = artifact()
  if (!built) die('electron-builder reported success but produced no .exe in dist/')
  console.log(`\n✓ ${built.path}`)
  console.log(`  ${(built.stat.size / 1024 / 1024).toFixed(1)} MB, one file, no installer`)
  console.log('  Copy it anywhere and run it. Settings and the token go in')
  console.log('  %APPDATA%\\meeting-support\\client.json -- sign out to revoke the token.')
}

await main()
