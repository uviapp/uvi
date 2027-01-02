const { chmodSync, copyFileSync, renameSync } = require('node:fs');
const { join } = require('node:path');
const pruneOnnxruntime = require('./prune-onnxruntime.cjs');
const packageStdio = require('./mcp-stdio.cjs');
const packageSeatHelper = require('./seat-helper.cjs');
const ensureVcRedist = require('./vc-redist.cjs');

// Общая точка входа AppImage, deb и pacman. Выбор Ozone происходит до main.
function installLinuxLauncher(context) {
  const launcher = join(context.appOutDir, context.packager.executableName);
  renameSync(launcher, launcher + '-bin');
  copyFileSync(join(__dirname, 'linux-launcher.sh'), launcher);
  chmodSync(launcher, 0o755);
}

module.exports = async function afterPack(context) {
  await pruneOnnxruntime(context);
  packageStdio(context);
  packageSeatHelper(context);
  if (context.electronPlatformName === 'win32' && context.targets.some(t => t.name === 'nsis')) {
    await ensureVcRedist();
  }
  if (context.electronPlatformName === 'linux') installLinuxLauncher(context);
};
