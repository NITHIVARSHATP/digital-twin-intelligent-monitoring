import { afterEach, describe, expect, it, vi } from "vitest";
import { MotorApiClient } from "./motorApi";

describe("MotorApiClient connection errors", () => {
  afterEach(() => vi.unstubAllGlobals());

  it("explains the configured backend and CORS check when the browser cannot fetch", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("Failed to fetch")));
    const api = new MotorApiClient("http://127.0.0.1:8010/");

    await expect(api.getHealth()).rejects.toMatchObject({
      statusCode: null,
      message: "Could not reach the backend at http://127.0.0.1:8010. Check that FastAPI is running and allows this frontend address in CORS.",
    });
  });
});
