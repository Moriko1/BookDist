import { useEffect, useState } from "react";
import { api, isError } from "../api";
import { EXPLORE } from "../messages";
import type { PassageText } from "../types";
import { PageShell } from "./PageShell";

export default function Passage({ chunkId }: { chunkId: string }) {
  const [passage, setPassage] = useState<PassageText | null>(null);
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    let active = true;
    api.passage(chunkId).then(result => {
      if (!active) return;
      if (isError(result)) setFailed(true);
      else setPassage(result);
    });
    return () => { active = false; };
  }, [chunkId]);
  return <PageShell wide>
    {passage ? <>
      <h1>{EXPLORE.passageSource(passage.book_title, passage.chapter)}</h1>
      <blockquote className="passage">{passage.text}</blockquote>
    </> : <p role="status">{failed ? EXPLORE.passageFailed : EXPLORE.passageLoading}</p>}
    <a href="/app">Open library</a>
  </PageShell>;
}
