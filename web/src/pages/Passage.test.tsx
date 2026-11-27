import { render, screen } from "@testing-library/react";
import { api } from "../api";
import { EXPLORE } from "../messages";
import Passage from "./Passage";

afterEach(() => vi.restoreAllMocks());

test("a citation opens the exact passage with its book and chapter", async () => {
  vi.spyOn(api, "passage").mockResolvedValue({
    chunk_id: "witness:001", book_id: "witness", book_title: "The Glass Ledger",
    chapter: 2, position_label: "", text: "Iona kept the tide record."
  });
  render(<Passage chunkId="witness:001" />);
  expect(await screen.findByRole("heading")).toHaveTextContent("The Glass Ledger · chapter 2");
  expect(screen.getByText("Iona kept the tide record.")).toBeVisible();
  expect(api.passage).toHaveBeenCalledWith("witness:001");
});

test("unavailable citations show the error without a passage", async () => {
  vi.spyOn(api, "passage").mockResolvedValue({ error: { code: "not_found", message: "Unavailable" } });
  render(<Passage chunkId="unknown" />);
  expect(await screen.findByText(EXPLORE.passageFailed)).toBeVisible();
  expect(screen.queryByRole("heading")).toBeNull();
});
