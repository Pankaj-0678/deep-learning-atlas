"use client";
import { useState } from "react";
import { RotateCcw } from "lucide-react";
import { Backprop, Recurrent, Gates } from "./sequence";
import { Attention } from "./attention";
import s from "./lab.module.css";
import { Dense } from "./dense";
import { BatchCredit, Curvature } from "./credit";
import { Transformer, Cost } from "./transformer";
import { Diffusion, Latent } from "./generative";
import { Embedding, Tokenization, Sampling, Position } from "./language";
import {
  Vector,
  Derivative,
  Activation,
  Optimizer,
  Convolution,
} from "./classic";

function Experiment({ id }: { id: number }) {
  switch (id) {
    case 23:
      return <BatchCredit />;
    case 24:
      return <Curvature />;
    case 4:
      return <Dense />;
    case 16:
      return <Transformer />;
    case 22:
      return <Cost />;
    case 19:
      return <Latent />;
    case 20:
    case 21:
      return <Diffusion two={id === 21} />;
    case 8:
      return <Embedding />;
    case 13:
      return <Tokenization />;
    case 17:
      return <Position />;
    case 18:
      return <Sampling />;
    case 1:
      return <Vector />;
    case 2:
      return <Derivative />;
    case 3:
      return <Optimizer />;
    case 6:
      return <Activation />;
    case 7:
      return <Convolution />;
    case 5:
      return <Backprop />;
    case 9:
    case 10:
      return <Recurrent reverse={id === 10} />;
    case 11:
    case 12:
      return <Gates gru={id === 12} />;
    case 14:
    case 15:
      return <Attention multi={id === 15} />;
    default:
      return null;
  }
}

export default function Lab({ id }: { id: number }) {
  const [session, reset] = useState(0);
  return (
    <div className={s.lab}>
      <Experiment key={id + "-" + session} id={id} />
      <div className={s.foot}>
        Illustrative data · live calculations
        <button onClick={() => reset((x) => x + 1)}>
          <RotateCcw size={13} /> Reset lab
        </button>
      </div>
    </div>
  );
}
