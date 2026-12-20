import React, { useCallback, useEffect, useRef, useState } from "react";
import { fetchHealth } from "./api/client.js";
import { EnhancePanel } from "./components/EnhancePanel.jsx";
import { GeneratePanel } from "./components/GeneratePanel.jsx";
import { ImageLightbox } from "./components/ImageLightbox.jsx";
import { InpaintPanel } from "./components/InpaintPanel.jsx";
import { OutpaintPanel } from "./components/OutpaintPanel.jsx";
import { StatusBar } from "./components/StatusBar.jsx";

const TABS = [
  { id: "generate", label: "Generate" },
  { id: "inpaint", label: "Inpaint" },
  { id: "outpaint", label: "Outpaint" },
  { id: "enhance", label: "Enhance & Export" },
];

export default function App() {
  const [activeTab, setActiveTab] = useState("generate");
  const [health, setHealth] = useState(null);
  const [healthLoading, setHealthLoading] = useState(true);
  const [history, setHistory] = useState([]);
  const [handoffs, setHandoffs] = useState({});
  const [lightboxItem, setLightboxItem] = useState(null);
  const tabRefs = useRef({});

  const refreshHealth = useCallback(async () => {
    setHealthLoading(true);
    try {
      const data = await fetchHealth();
      setHealth(data);
    } catch {
      setHealth({ mlApiConnected: false });
    } finally {
      setHealthLoading(false);
    }
  }, []);

  useEffect(() => {
    refreshHealth();
  }, [refreshHealth]);

  function handleJobComplete(record) {
    setHistory((prev) => [record, ...prev].slice(0, 10));
    refreshHealth();
  }

  function handleSendToTab(targetTab, record) {
    setHandoffs((prev) => ({
      ...prev,
      [targetTab]: { ...record, handoffAt: Date.now() },
    }));
    setActiveTab(targetTab);
  }

  function handleTabKeyDown(event, index) {
    let nextIndex = null;
    if (event.key === "ArrowRight") nextIndex = (index + 1) % TABS.length;
    if (event.key === "ArrowLeft") nextIndex = (index - 1 + TABS.length) % TABS.length;
    if (event.key === "Home") nextIndex = 0;
    if (event.key === "End") nextIndex = TABS.length - 1;

    if (nextIndex !== null) {
      event.preventDefault();
      const targetTab = TABS[nextIndex];
      setActiveTab(targetTab.id);
      tabRefs.current[targetTab.id]?.focus();
    }
  }

  return (
    <div className="app-shell">
      <a href="#main-content" className="skip-link visually-hidden">
        Skip to main content
      </a>

      <header className="app-header">
        <div className="brand-lockup">
          <div className="brand-mark" aria-hidden="true">
            GX
          </div>
          <div>
            <h1 className="brand-title">GenFillX Studio</h1>
            <p className="brand-subtitle">
              Quantized FLUX Generation, Magic Inpainting &amp; Upscale Suite
            </p>
          </div>
        </div>
        <StatusBar health={health} loading={healthLoading} onRefresh={refreshHealth} />
      </header>

      <main id="main-content" tabIndex={-1}>
        <div className="tablist" role="tablist" aria-label="GenFillX studio workflows">
          {TABS.map((tab, index) => {
            const selected = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                ref={(el) => {
                  tabRefs.current[tab.id] = el;
                }}
                type="button"
                role="tab"
                id={`tab-${tab.id}`}
                aria-selected={selected}
                tabIndex={selected ? 0 : -1}
                className="tab-button"
                onClick={() => setActiveTab(tab.id)}
                onKeyDown={(e) => handleTabKeyDown(e, index)}
              >
                {tab.label}
              </button>
            );
          })}
        </div>

        <section
          role="tabpanel"
          aria-labelledby="tab-generate"
          hidden={activeTab !== "generate"}
        >
          <GeneratePanel
            onJobComplete={handleJobComplete}
            onSendToTab={handleSendToTab}
            onInspect={setLightboxItem}
          />
        </section>

        <section
          role="tabpanel"
          aria-labelledby="tab-inpaint"
          hidden={activeTab !== "inpaint"}
        >
          <InpaintPanel
            onJobComplete={handleJobComplete}
            handoffImage={handoffs.inpaint}
            onSendToTab={handleSendToTab}
            onInspect={setLightboxItem}
          />
        </section>

        <section
          role="tabpanel"
          aria-labelledby="tab-outpaint"
          hidden={activeTab !== "outpaint"}
        >
          <OutpaintPanel
            onJobComplete={handleJobComplete}
            handoffImage={handoffs.outpaint}
            onSendToTab={handleSendToTab}
            onInspect={setLightboxItem}
          />
        </section>

        <section
          role="tabpanel"
          aria-labelledby="tab-enhance"
          hidden={activeTab !== "enhance"}
        >
          <EnhancePanel handoffImage={handoffs.enhance} />
        </section>

        {history.length > 0 && (
          <aside className="filmstrip-card" aria-label="Session filmstrip">
            <div className="rail-header" style={{ marginBottom: "0.75rem" }}>
              <h2 style={{ margin: 0, fontSize: "1rem" }}>Session History</h2>
              <span className="field-hint">{history.length} recent image(s)</span>
            </div>
            <div className="history-strip">
              {history.map((item) => (
                <div key={item.jobId} className="history-card">
                  <button
                    type="button"
                    className="image-thumb-btn"
                    onClick={() => setLightboxItem(item)}
                    aria-label={`Preview ${item.prompt}`}
                  >
                    <img src={item.dataUrl} alt={item.prompt} />
                  </button>
                  <span className="history-caption" title={item.prompt}>
                    {item.prompt}
                  </span>
                  <div className="btn-row">
                    <a
                      className="btn btn-compact"
                      href={item.dataUrl}
                      download={`genfillx-${item.jobId}.png`}
                    >
                      Save
                    </a>
                    <button
                      type="button"
                      className="btn btn-compact"
                      onClick={() => handleSendToTab("enhance", item)}
                    >
                      Enhance
                    </button>
                  </div>
                </div>
              ))}
            </div>
          </aside>
        )}
      </main>

      <ImageLightbox
        item={lightboxItem}
        onClose={() => setLightboxItem(null)}
        onSendToTab={handleSendToTab}
      />
    </div>
  );
}
