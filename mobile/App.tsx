// Minimal React Native (Expo) client: sign in -> pick/create case -> capture or choose photo -> server quality check -> upload -> result.
// NOT run on a device or emulator in the authoring environment: treat as a starting point and test it on your phone.
// Set extra.apiUrl in app.json to your PC's LAN address (e.g. http://192.168.1.20:8000) and allow it through Windows Firewall.
import Constants from "expo-constants";
import * as ImagePicker from "expo-image-picker";
import * as SecureStore from "expo-secure-store";
import { useState } from "react";
import { ActivityIndicator, Alert, Button, Image, SafeAreaView, ScrollView, Text, TextInput, View } from "react-native";

const API = (Constants.expoConfig?.extra as any)?.apiUrl as string;
let token = "";
const call = async (path: string, init: RequestInit = {}) => {
  const r = await fetch(`${API}${path}`, { ...init, headers: { ...(init.headers as any), Authorization: `Bearer ${token}` } });
  const body = await r.json().catch(() => null);
  if (!r.ok) throw Object.assign(new Error(typeof body?.detail === "string" ? body.detail : `Error ${r.status}`), { body });
  return body;
};

export default function App() {
  const [email, setEmail] = useState(""); const [pw, setPw] = useState(""); const [authed, setAuthed] = useState(false);
  const [caseId, setCaseId] = useState<string | null>(null); const [uri, setUri] = useState<string | null>(null);
  const [busy, setBusy] = useState(false); const [quality, setQuality] = useState<any>(null); const [result, setResult] = useState<any>(null);

  const login = async () => {
    try {
      const r = await fetch(`${API}/api/auth/login`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ email, password: pw }) });
      const d = await r.json(); if (!r.ok) throw new Error(d.detail); token = d.access_token; await SecureStore.setItemAsync("refresh", d.refresh_token); setAuthed(true);
    } catch (e: any) { Alert.alert("Sign-in failed", e.message); }
  };
  const newCase = async () => { const c = await call("/api/cases", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ patient_ref: "mobile-demo" }) }); setCaseId(c.id); };
  const pick = async (camera: boolean) => {
    const perm = camera ? await ImagePicker.requestCameraPermissionsAsync() : await ImagePicker.requestMediaLibraryPermissionsAsync();
    if (!perm.granted) return Alert.alert("Permission needed");
    const res = await (camera ? ImagePicker.launchCameraAsync : ImagePicker.launchImageLibraryAsync)({ allowsEditing: true, quality: 0.9, mediaTypes: ["images"] });
    if (res.canceled) return; setUri(res.assets[0].uri); setResult(null); setQuality(null);
    const fd = new FormData(); fd.append("image", { uri: res.assets[0].uri, name: "capture.jpg", type: "image/jpeg" } as any);
    setBusy(true); try { setQuality((await call("/api/quality/check", { method: "POST", body: fd })).quality); } catch (e: any) { Alert.alert("Check failed", e.message); } finally { setBusy(false); }
  };
  const upload = async () => {
    if (!uri || !caseId) return; setBusy(true);
    const fd = new FormData(); fd.append("image", { uri, name: "capture.jpg", type: "image/jpeg" } as any); fd.append("image_source", "camera");
    try { const r = await call(`/api/cases/${caseId}/analyses`, { method: "POST", body: fd }); setResult(await call(`/api/analyses/${r.id}`)); }
    catch (e: any) { Alert.alert("Not analysed", e.message); } finally { setBusy(false); }
  };

  if (!authed) return (<SafeAreaView style={{ padding: 24, gap: 12 }}><Text style={{ fontSize: 28, fontWeight: "600" }}>DermAI</Text>
    <TextInput placeholder="Email" autoCapitalize="none" value={email} onChangeText={setEmail} style={{ borderWidth: 1, padding: 10 }} />
    <TextInput placeholder="Password" secureTextEntry value={pw} onChangeText={setPw} style={{ borderWidth: 1, padding: 10 }} /><Button title="Sign in" onPress={login} /></SafeAreaView>);
  return (
    <SafeAreaView style={{ flex: 1 }}><ScrollView contentContainerStyle={{ padding: 20, gap: 12 }}>
      <Text style={{ fontSize: 22, fontWeight: "600" }}>New analysis</Text>
      {!caseId ? <Button title="Create a case" onPress={newCase} /> : <Text>Case ready.</Text>}
      <View style={{ flexDirection: "row", gap: 8 }}><Button title="Camera" onPress={() => pick(true)} disabled={!caseId} /><Button title="Gallery" onPress={() => pick(false)} disabled={!caseId} /></View>
      {uri && <Image source={{ uri }} style={{ width: "100%", height: 260 }} resizeMode="contain" />}
      {busy && <ActivityIndicator />}
      {quality && <View><Text style={{ fontWeight: "600" }}>Quality: {String(quality.overall).toUpperCase()} ({quality.score}/100)</Text>{quality.reasons.map((r: string) => <Text key={r}>• {r}</Text>)}
        <Button title="Upload and analyse" onPress={upload} disabled={quality.overall === "poor" || busy} /></View>}
      {result && <View><Text style={{ fontSize: 20 }}>{result.predicted_condition ?? "No model prediction"}</Text>{result.confidence != null && <Text>Confidence {(result.confidence * 100).toFixed(1)}%</Text>}
        {result.top_n_predictions.map((t: any) => <Text key={t.label}>{t.label}: {(t.probability * 100).toFixed(1)}%</Text>)}</View>}
      <Text style={{ fontSize: 12, color: "#555" }}>AI-assisted screening aid. Not a medical diagnosis. See a healthcare professional.</Text>
    </ScrollView></SafeAreaView>
  );
}
