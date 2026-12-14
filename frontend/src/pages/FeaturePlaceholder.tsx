import type { SiteModule } from '../nav'

type Props = {
  module: SiteModule
}

export default function FeaturePlaceholder({ module }: Props) {
  return (
    <section className="page placeholder-page">
      <div className="hero hero-compact">
        <h1 className="section-title">{module.title}</h1>
      </div>
    </section>
  )
}
