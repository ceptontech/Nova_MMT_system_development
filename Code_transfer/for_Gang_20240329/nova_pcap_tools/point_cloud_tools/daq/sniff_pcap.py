import time

from .sniffer import CeptonSniffer


def sniff_pcap(pcap_file: str, address: str, *, capture_time: float = 1):
    sniffer = CeptonSniffer(address)
    sniffer.start_capture(pcap_file)
    time.sleep(capture_time)
    sniffer.stop_capture()
