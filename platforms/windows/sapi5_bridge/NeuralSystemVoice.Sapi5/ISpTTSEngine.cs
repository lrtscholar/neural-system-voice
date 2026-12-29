using System;
using System.Runtime.InteropServices;

namespace NeuralSystemVoice.Sapi5;

/// <summary>
/// Minimal Windows SAPI 5 COM interface definitions (sapi.h / sapiddk.h)
/// allowing .NET 8 COM-hosted servers to act as native Windows System TTS Engines
/// consumed by Narrator, Edge, Office, PowerShell System.Speech, and NVDA/JAWS.
/// </summary>
public static class SapiGuids
{
    public const string EngineClsid = "8E4B2F91-6C3D-4A1E-9B7F-3D5C1A8E2F04";
    public static readonly Guid SpdfIdWaveFormatEx = new("C31ADBAE-527F-4FF5-A230-F62BB61FF70C");
    public static readonly Guid SpdfIdText = new("7CEEF9F9-3D13-11D2-9EE7-00C04F797396");
}

[StructLayout(LayoutKind.Sequential, Pack = 1)]
public struct WaveFormatEx
{
    public ushort wFormatTag;      // 1 = WAVE_FORMAT_PCM
    public ushort nChannels;       // 1 = Mono
    public uint nSamplesPerSec;    // 24000 Hz
    public uint nAvgBytesPerSec;   // 48000 bytes/sec (24kHz * 2)
    public ushort nBlockAlign;     // 2 bytes
    public ushort wBitsPerSample;  // 16-bit PCM
    public ushort cbSize;          // 0
}

[StructLayout(LayoutKind.Sequential)]
public struct SpvTextFrag
{
    public IntPtr pNext;           // SPVTEXTFRAG*
    public SpvState State;
    public IntPtr pTextStart;      // LPCWSTR
    public uint ulTextLen;
    public uint ulTextSrcOffset;
}

[StructLayout(LayoutKind.Sequential)]
public struct SpvState
{
    public int eAction;
    public ushort LangID;
    public ushort wReserved;
    public int EmphAdj;
    public int RateAdj;
    public uint Volume;
    public int PitchAdj;
    public uint SilenceMSecs;
    public IntPtr pPhoneIds;
    public int ePartOfSpeech;
    public SpvContext Context;
}

[StructLayout(LayoutKind.Sequential)]
public struct SpvContext
{
    public IntPtr pCategory;
    public IntPtr pBefore;
    public IntPtr pAfter;
}

[Flags]
public enum SpvActions : uint
{
    None = 0,
    Abort = 1 << 1,
    Skip = 1 << 2,
    Volume = 1 << 3,
    Rate = 1 << 4,
    RealTime = 1 << 5
}

[ComImport]
[Guid("14056589-E16C-11D2-BB90-00C04F8EE6C0")]
[InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
public interface ISpObjectToken
{
    [PreserveSig] int SetId([MarshalAs(UnmanagedType.LPWStr)] string? pszCategoryId, [MarshalAs(UnmanagedType.LPWStr)] string pszTokenId, int fCreateIfNotExist);
    [PreserveSig] int GetId([MarshalAs(UnmanagedType.LPWStr)] out string ppszCoMemTokenId);
    [PreserveSig] int GetCategory(out IntPtr ppTokenCategory);
    [PreserveSig] int CreateInstance(IntPtr pUnkOuter, uint dwClsContext, ref Guid riid, out IntPtr ppvObject);
    [PreserveSig] int GetStorageFileName(ref Guid clsidCaller, [MarshalAs(UnmanagedType.LPWStr)] string pszValueName, [MarshalAs(UnmanagedType.LPWStr)] string? pszFileNameSpecifier, uint nFolder, [MarshalAs(UnmanagedType.LPWStr)] out string ppszFilePath);
    [PreserveSig] int RemoveStorageFileName(ref Guid clsidCaller, [MarshalAs(UnmanagedType.LPWStr)] string pszKeyName, int fDeleteFile);
    [PreserveSig] int Remove(IntPtr pclsidCaller);
    [PreserveSig] int IsUISupported([MarshalAs(UnmanagedType.LPWStr)] string pszTypeOfUI, IntPtr pvExtraData, uint cbExtraData, IntPtr punkObject, out int pfSupported);
    [PreserveSig] int DisplayUI(IntPtr hwndParent, [MarshalAs(UnmanagedType.LPWStr)] string pszTitle, [MarshalAs(UnmanagedType.LPWStr)] string pszTypeOfUI, IntPtr pvExtraData, uint cbExtraData, IntPtr punkObject);
    [PreserveSig] int MatchesAttributes([MarshalAs(UnmanagedType.LPWStr)] string pszAttributes, out int pfMatches);
}

[ComImport]
[Guid("5B559F40-E952-11D2-BB91-00C04F8EE6C0")]
[InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
public interface ISpObjectWithToken
{
    [PreserveSig]
    int SetObjectToken(ISpObjectToken pToken);

    [PreserveSig]
    int GetObjectToken(out ISpObjectToken? ppToken);
}

[ComImport]
[Guid("9880499B-CCE9-11D2-B503-00C04F797396")]
[InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
public interface ISpTTSEngineSite
{
    // ISpEventSink
    [PreserveSig] int AddEvents(IntPtr pEventArray, uint ulCount);
    [PreserveSig] int GetEventInterest(out ulong pullEventInterest);

    // ISpTTSEngineSite
    [PreserveSig] uint GetActions();
    [PreserveSig] int Write(IntPtr pBuff, uint cb, out uint pcbWritten);
    [PreserveSig] int GetRate(out int pRateAdjust);
    [PreserveSig] int GetVolume(out ushort pusVolume);
    [PreserveSig] int GetSkipInfo(out int peType, out int plNumItems);
    [PreserveSig] int CompleteSkip(int ulNumSkipped);
}

[ComImport]
[Guid("A74D7C8E-4CC5-4F2F-A6EB-804DEE18500E")]
[InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
public interface ISpTTSEngine
{
    [PreserveSig]
    int Speak(
        uint dwSpeakFlags,
        ref Guid rguidFormatId,
        IntPtr pWaveFormatEx,
        IntPtr pTextFragList,
        ISpTTSEngineSite pOutputSite);

    [PreserveSig]
    int GetOutputFormat(
        ref Guid pTargetFmtId,
        IntPtr pTargetWaveFormatEx,
        out Guid pOutputFormatId,
        out IntPtr ppCoMemOutputWaveFormatEx);
}
