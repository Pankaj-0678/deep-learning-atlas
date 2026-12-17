export type Question={question:string;options:string[];answer:number;hint:string;explanation:string}
export type Card={id:string;module:number;title:string;summary:string;minutes:number;difficulty:string;prerequisites:string[];labs:number[]}
export type TraceStep={line:number;variables:string[];title:string;explanation:string;steps:number[]}
export type Variant={name:string;source:string;html:string;path:string;guide?:TraceStep[]}
export type Lesson=Card&{objectives:string[];quiz:Question[];html:string;outline:string[];code:Variant[]}
export type Project={id:string;title:string;lesson:string;difficulty:string;goal:string;data:string;steps:string[];metric:string;debug:string;challenge:string}
export const pad=(n:number)=>String(n).padStart(2,"0")
export const parts=["Foundations","Neural networks","Computer vision","Natural language processing","Sequence modeling","Attention & transformers","Generative deep learning","Advanced topics"]
export const ranges=[[1,5],[6,9],[10,10],[11,12],[13,17],[18,21],[22,25],[26,28]]
export const modules=["Introduction to AI","Python for deep learning","Linear algebra","Calculus","Probability & information","Building a learning model","Neural network fundamentals","Backpropagation","Optimization & training","Convolutional networks","Text representation","Word embeddings","Recurrent neural networks","Backpropagation through time","Long short-term memory","Gated recurrent units","Sequence to sequence","Attention","Transformers","Transformer backpropagation","Modern language models","Autoencoders","Variational autoencoders","Generative adversarial networks","Diffusion models","Modern architectures","Practical engineering","Independent research"]
