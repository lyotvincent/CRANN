import type { ReactNode } from 'react'
export default function ActionMenu({label='Export',children}:{label?:string;children:ReactNode}) {
  return <details className="action-menu" onClick={e=>{if((e.target as HTMLElement).closest('button,a'))e.currentTarget.open=false}}><summary>{label}<span className="action-menu-chevron" aria-hidden="true" /></summary><div className="action-menu-items">{children}</div></details>
}
