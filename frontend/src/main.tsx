import "@fontsource-variable/geist";
import "@fontsource-variable/geist-mono";
import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { LazyMotion, MotionConfig } from "motion/react";
import { App } from "./App";
import { ErrorBoundary } from "./components/ErrorBoundary";
import "./index.css";

const loadMotionFeatures = () => import("./motion/features").then((m) => m.default);

const rootElement = document.getElementById("root");
if (!rootElement) {
  throw new Error("Root element #root not found");
}

try {
  createRoot(rootElement).render(
    <StrictMode>
      <MotionConfig
        reducedMotion="user"
        transition={{ duration: 0.18, ease: [0.22, 1, 0.36, 1] }}
      >
        <LazyMotion features={loadMotionFeatures} strict>
          <ErrorBoundary scope="Application">
            <App />
          </ErrorBoundary>
        </LazyMotion>
      </MotionConfig>
    </StrictMode>,
  );
} catch (error) {
  console.error("Failed to initialize application:", error);
  rootElement.textContent =
    "Unable to initialize the application. Please reload the page.";
}
