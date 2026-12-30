from scripts.sources_blogs import (
    canonical_url,
    parse_post_page,
    parse_rss,
    parse_sitemap,
    strip_html,
)

RSS_FIXTURE = b"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:content="http://purl.org/rss/1.0/modules/content/">
  <channel>
    <title>Test Lab</title>
    <item>
      <title>Scaling <![CDATA[Reinforcement Learning]]> for Reasoning</title>
      <link>https://example.com/blog/rl-reasoning?utm_source=rss</link>
      <description><![CDATA[<p>We present a method for <b>post-training</b> large models.</p>]]></description>
      <pubDate>Tue, 15 Apr 2025 08:30:00 GMT</pubDate>
    </item>
    <item>
      <title>No link item</title>
    </item>
  </channel>
</rss>
"""

ATOM_FIXTURE = b"""<?xml version="1.0" encoding="utf-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <title>Mixture of Experts Inference</title>
    <link href="https://example.org/posts/moe" />
    <summary>Serving sparse models efficiently.</summary>
    <published>2024-03-01T12:00:00Z</published>
  </entry>
</feed>
"""


def test_parse_rss_and_atom():
    items = parse_rss(RSS_FIXTURE)
    assert len(items) == 1
    assert items[0]["t"] == "Scaling Reinforcement Learning for Reasoning"
    assert items[0]["url"] == "https://example.com/blog/rl-reasoning"
    assert "<b>" not in items[0]["ab"]
    assert items[0]["d"] == "2025-04-15"

    atom = parse_rss(ATOM_FIXTURE)
    assert len(atom) == 1
    assert atom[0]["url"] == "https://example.org/posts/moe"
    assert atom[0]["d"] == "2024-03-01"


def test_parse_sitemap_index_and_urls():
    sm_index = b"""<sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
      <sitemap><loc>https://example.com/sitemap-0.xml</loc></sitemap>
    </sitemapindex>"""
    children, urls = parse_sitemap(sm_index)
    assert children == ["https://example.com/sitemap-0.xml"]
    assert urls == []

    urlset = b"""<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
      <url><loc>https://example.com/research/a</loc><lastmod>2025-11-02</lastmod></url>
    </urlset>"""
    _, urls = parse_sitemap(urlset)
    assert urls == [("https://example.com/research/a", "2025-11-02")]


def test_parse_post_page_meta():
    html_doc = """<html><head>
      <meta property="og:title" content="Constitutional AI &amp; Alignment | Anthropic">
      <meta property="og:description" content="A method for training AI systems using AI feedback.">
      <meta property="article:published_time" content="2022-12-15T09:00:00.000Z">
      <link rel="canonical" href="https://arxiv.org/abs/2212.08073">
    </head><body>text</body></html>"""
    m = parse_post_page(html_doc)
    assert m["t"] == "Constitutional AI & Alignment"
    assert m["ab"].startswith("A method for training")
    assert m["d"] == "2022-12-15"
    assert m["ax"] == "2212.08073"
    assert canonical_url("https://Example.com/a/?utm_campaign=x") == "https://example.com/a"
    assert strip_html("<p>a&nbsp; b</p>") == "a b"
