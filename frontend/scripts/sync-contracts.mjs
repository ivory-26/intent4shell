import fs from "node:fs";
import path from "node:path";

const frontendDir = path.resolve(import.meta.dirname, "..");
const contractsDir = path.resolve(frontendDir, "..", "contracts");
const outDir = path.resolve(frontendDir, "public", "contracts");

const requiredRootFiles = ["label_map.json", "queue_map.json"];

fs.mkdirSync(outDir, { recursive: true });

if (!fs.existsSync(contractsDir)) {
  if (process.env.ALLOW_MISSING_CONTRACTS === "1") {
    console.warn(
      `[sync-contracts] ${contractsDir} not found (ALLOW_MISSING_CONTRACTS=1); created empty public/contracts/`,
    );
    process.exit(0);
  }
  console.error(
    `[sync-contracts] Missing contracts directory: ${contractsDir}`,
  );
  process.exit(1);
}

for (const filename of requiredRootFiles) {
  const src = path.join(contractsDir, filename);
  if (!fs.existsSync(src)) {
    console.error(`[sync-contracts] Missing required contract file: ${src}`);
    process.exit(1);
  }
  fs.copyFileSync(src, path.join(outDir, filename));
}

const policyFiles = fs
  .readdirSync(contractsDir)
  .filter((f) => /^routing_policy.*\.json$/.test(f));
if (policyFiles.length === 0) {
  console.error(
    `[sync-contracts] Missing required routing_policy*.json in: ${contractsDir}`,
  );
  process.exit(1);
}
for (const filename of policyFiles) {
  fs.copyFileSync(path.join(contractsDir, filename), path.join(outDir, filename));
}

const mocksDir = path.join(contractsDir, "mocks");
if (!fs.existsSync(mocksDir)) {
  console.error(`[sync-contracts] Missing required mocks directory: ${mocksDir}`);
  process.exit(1);
}

const mockFiles = fs.readdirSync(mocksDir).filter((f) => f.endsWith(".json"));
for (const filename of mockFiles) {
  fs.copyFileSync(path.join(mocksDir, filename), path.join(outDir, filename));
}

console.log(
  `[sync-contracts] Synced ${requiredRootFiles.length} root files, ${policyFiles.length} policy file(s), and ${mockFiles.length} mock files to public/contracts/`,
);
