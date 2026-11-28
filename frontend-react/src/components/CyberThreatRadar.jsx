import { memo } from 'react';
import './CyberThreatRadar.css';

const NETWORK_NODES = [
  { id: 'n1', x: 76, y: 92, color: '#06b6d4', r: 6 },
  { id: 'n2', x: 324, y: 92, color: '#00d4aa', r: 6 },
  { id: 'n3', x: 348, y: 204, color: '#3b82f6', r: 6 },
  { id: 'n4', x: 312, y: 318, color: '#06b6d4', r: 6 },
  { id: 'n5', x: 88, y: 318, color: '#00d4aa', r: 6 },
  { id: 'n6', x: 52, y: 204, color: '#3b82f6', r: 6 },
];

function CyberThreatRadar() {
  return (
    <div
      className="radar-stage"
      role="img"
      aria-label="Decorative AI Cyber Threat Detection radar and shield visualization"
    >
      <div className="radar-sweep" aria-hidden="true" />

      <div className="radar-label tl" aria-hidden="true">
        <span className="radar-label-dot" />
        URL SCANNING
      </div>
      <div className="radar-label tr" aria-hidden="true">
        <span className="radar-label-dot" />
        THREAT DETECTION
      </div>
      <div className="radar-label bl" aria-hidden="true">
        <span className="radar-label-dot" />
        ML CLASSIFICATION
      </div>
      <div className="radar-label br" aria-hidden="true">
        <span className="radar-label-dot" />
        SHAP ANALYSIS
      </div>

      <svg
        className="radar-svg"
        viewBox="0 0 400 400"
        fill="none"
        xmlns="http://www.w3.org/2000/svg"
        aria-hidden="true"
      >
        <defs>
          <radialGradient id="shieldCoreGlow" cx="50%" cy="50%" r="50%">
            <stop offset="0%" stopColor="#00d4aa" stopOpacity="0.45" />
            <stop offset="65%" stopColor="#06b6d4" stopOpacity="0.14" />
            <stop offset="100%" stopColor="#070b14" stopOpacity="0" />
          </radialGradient>
          <linearGradient id="shieldStroke" x1="150" y1="125" x2="250" y2="275" gradientUnits="userSpaceOnUse">
            <stop offset="0%" stopColor="#00d4aa" />
            <stop offset="55%" stopColor="#06b6d4" />
            <stop offset="100%" stopColor="#3b82f6" />
          </linearGradient>
          <linearGradient id="shieldFill" x1="200" y1="130" x2="200" y2="275" gradientUnits="userSpaceOnUse">
            <stop offset="0%" stopColor="#00d4aa" stopOpacity="0.24" />
            <stop offset="100%" stopColor="#0f1729" stopOpacity="0.88" />
          </linearGradient>
          <filter id="softGlow" x="-30%" y="-30%" width="160%" height="160%">
            <feGaussianBlur stdDeviation="4" result="blur" />
            <feMerge>
              <feMergeNode in="blur" />
              <feMergeNode in="SourceGraphic" />
            </feMerge>
          </filter>
        </defs>

        {/* Concentric radar rings */}
        <circle
          className="radar-ring-outer"
          cx="200"
          cy="200"
          r="164"
          stroke="rgba(6, 182, 212, 0.28)"
          strokeWidth="1.2"
        />
        <circle
          className="radar-ring-mid"
          cx="200"
          cy="200"
          r="122"
          stroke="rgba(0, 212, 170, 0.28)"
          strokeWidth="1.2"
        />
        <circle
          cx="200"
          cy="200"
          r="78"
          stroke="rgba(59, 130, 246, 0.25)"
          strokeWidth="1"
        />

        {/* Crosshair axes */}
        <line x1="200" y1="30" x2="200" y2="370" stroke="rgba(6, 182, 212, 0.12)" strokeWidth="1" />
        <line x1="30" y1="200" x2="370" y2="200" stroke="rgba(6, 182, 212, 0.12)" strokeWidth="1" />

        {/* Central glowing aura */}
        <circle className="radar-shield-aura" cx="200" cy="200" r="88" fill="url(#shieldCoreGlow)" />

        {/* Connected network lines & moving request particles */}
        {NETWORK_NODES.map((node, idx) => {
          const pathId = `req-path-${node.id}`;
          return (
            <g key={node.id}>
              <path
                id={pathId}
                d={`M ${node.x} ${node.y} L 200 200`}
                stroke="rgba(6, 182, 212, 0.35)"
                strokeWidth="1.3"
                className="radar-link"
              />
              <circle
                cx={node.x}
                cy={node.y}
                r={node.r + 5}
                fill={node.color}
                fillOpacity="0.14"
                className="radar-node"
              />
              <circle
                cx={node.x}
                cy={node.y}
                r={node.r}
                fill="#0b1222"
                stroke={node.color}
                strokeWidth="2"
              />
              <circle r="2.8" fill={idx % 2 === 0 ? '#00d4aa' : '#06b6d4'} className="radar-particle">
                <animateMotion dur={`${2.4 + idx * 0.35}s`} repeatCount="indefinite" begin={`${idx * 0.4}s`}>
                  <mpath href={`#${pathId}`} />
                </animateMotion>
              </circle>
            </g>
          );
        })}

        {/* Central cybersecurity shield */}
        <g filter="url(#softGlow)">
          <path
            d="M200 132 L254 154 V199 C254 234 231 261 200 273 C169 261 146 234 146 199 V154 L200 132 Z"
            fill="url(#shieldFill)"
            stroke="url(#shieldStroke)"
            strokeWidth="2.6"
          />
          <path
            d="M200 146 L241 163 V198 C241 225 223 246 200 257 C177 246 159 225 159 198 V163 L200 146 Z"
            stroke="rgba(0, 212, 170, 0.3)"
            strokeWidth="1"
          />
          {/* Check/AI core inside shield */}
          <circle cx="200" cy="198" r="18" fill="rgba(0, 212, 170, 0.14)" stroke="#00d4aa" strokeWidth="1.5" />
          <path
            d="M192 198 L198 204 L210 191"
            stroke="#00d4aa"
            strokeWidth="2.8"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
        </g>
      </svg>
    </div>
  );
}

export default memo(CyberThreatRadar);
