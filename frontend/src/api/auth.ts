import { apiRequest, setStoredToken } from "./client";
import type { DoctorProfile, TokenResponse } from "../types/clinical";

export async function registerDoctor(payload: {
  email: string;
  password: string;
  full_name: string;
  specialty?: string;
  hospital_name?: string;
}): Promise<TokenResponse> {
  const res = await apiRequest<TokenResponse>("/api/v1/auth/register", {
    method: "POST",
    body: JSON.stringify(payload),
  });
  setStoredToken(res.access_token);
  return res;
}

export async function loginDoctor(payload: {
  email: string;
  password: string;
}): Promise<TokenResponse> {
  const res = await apiRequest<TokenResponse>("/api/v1/auth/login", {
    method: "POST",
    body: JSON.stringify(payload),
  });
  setStoredToken(res.access_token);
  return res;
}

export async function fetchCurrentDoctor(): Promise<DoctorProfile> {
  return apiRequest<DoctorProfile>("/api/v1/auth/me");
}
