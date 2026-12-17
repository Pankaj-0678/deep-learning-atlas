import type {Metadata} from "next"
import "@fontsource-variable/inter"
import "@fontsource/jetbrains-mono/latin-400.css"
import "katex/dist/katex.min.css"
import "./globals.css"
import Link from "next/link"
import {Nav} from "@/components/Nav"
import {Provider} from "@/components/State"
export const metadata:Metadata={title:{default:"Deep Learning Atlas",template:"%s · Deep Learning Atlas"},description:"An interactive textbook on neural networks. Derive equations, change parameters and run code from first principles."}
export default function Layout({children}:{children:React.ReactNode}){
return <html lang="en"><body><Provider><a className="skip" href="#main">Skip to content</a><Nav/><main id="main">{children}</main>
<footer className="container flex wrap"><b>Deep Learning Atlas</b><Link href="/about/">About</Link><Link href="/references/">References</Link><Link href="/progress/">My progress</Link><Link href="/search/">Search</Link></footer></Provider></body></html>}
