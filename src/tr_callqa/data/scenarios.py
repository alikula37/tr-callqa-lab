# ruff: noqa: E501
"""Small Turkish telecom scenarios for synthetic calls.

These are templates, not a benchmark. They exist to exercise the pipeline and
to give the empathy/QA experiments a controlled set of situations.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass

from tr_callqa.data.schema import Role, Turn

DEFECTS = (
    "missing_verification",
    "missing_empathy",
    "wrong_policy",
    "premature_close",
    "overtalk",
)

_EMPATHY_MARKERS = (
    "anlıyorum",
    "haklısınız",
    "üzgünüm",
    "üzülmeyin",
    "can sıkıcı",
    "sizi anlıyorum",
    "maalesef",
    "endişenizi",
)

_VERIFICATION_MARKERS = (
    "doğrula",
    "son dört",
    "kimlik",
    "teyit",
    "güvenlik",
)


@dataclass(frozen=True)
class Scenario:
    key: str
    domain: str
    turns: tuple[tuple[Role, str], ...]


SCENARIOS: dict[str, Scenario] = {
    "billing_dispute": Scenario(
        key="billing_dispute",
        domain="billing",
        turns=(
            (
                "customer",
                "Merhaba, son faturamda iki katı bir tutar görüyorum. Bu ay ekstra bir şey yapmadım, açıklayabilir misiniz?",
            ),
            (
                "agent",
                "Merhaba, ben müşteri hizmetlerinden Deniz. Faturadaki artışı birlikte inceleyelim. Önce kimliğinizi doğrulamak için hattın sahibinin son dört hanesini paylaşabilir misiniz?",
            ),
            ("customer", "Tabii, son dört hane 4821."),
            (
                "agent",
                "Teşekkür ederim. Faturanızda 250 TL'lik bir paket değişikliği görünüyor. Bu değişiklik 12 ay taahhüt kapsamında yapılmış. İsterseniz önceki paketinize dönüş seçeneklerini konuşalım.",
            ),
            ("customer", "Ben böyle bir değişiklik istemedim, bu nasıl oldu?"),
            (
                "agent",
                "Haklısınız, bu sizin için sürpriz olmuş; sizi anlıyorum. Değişikliğin ne zaman yapıldığını kontrol ediyorum. Onayınız olmadan yapılmışsa düzeltme talebi oluşturacağım.",
            ),
            ("customer", "Peki ne zaman düzelir?"),
            (
                "agent",
                "Talebi şimdi açıyorum. Üç iş günü içinde sonuçlanması bekleniyor; referans numarasını mesajla göndereceğim. Başka bir konuda yardımcı olabilir miyim?",
            ),
            ("customer", "Hayır, teşekkürler."),
        ),
    ),
    "internet_outage": Scenario(
        key="internet_outage",
        domain="technical_support",
        turns=(
            (
                "customer",
                "Üç gündür internetim yok. Evden çalışıyorum, artık işlerim aksadı. Ne zaman düzelecek?",
            ),
            (
                "agent",
                "Merhaba, ben teknik destekten Ece. Üç gündür bağlantı kuramamanız gerçekten can sıkıcı; sizi anlıyorum. Hattınızı doğrulamak için abone numaranızın son dört hanesini alabilir miyim?",
            ),
            ("customer", "Son dört hane 7390."),
            (
                "agent",
                "Teşekkür ederim. Bölgenizde bir arıza kaydı görünüyor. Ekipler kabloda bir sorun tespit etmiş. Tahmini düzelme süresi bugün saat 18.00.",
            ),
            ("customer", "Bugün kesin düzelecek mi? Çok mağdur oldum."),
            (
                "agent",
                "Kesin saat vermek zor, ama kaydınızı önceliklendirdim. Arıza ekibi tamamlandığında size mesaj gelecek. Bu arada mobil hattınızdan geçici olarak bağlanabilirsiniz.",
            ),
            ("customer", "Mobil hattımda yeterli veri yok."),
            (
                "agent",
                "Anlıyorum. Size bugün için geçici 5 GB hediye tanımlıyorum; onaylandığında mesaj gelecek. Başka bir konuda yardımcı olabilir miyim?",
            ),
            ("customer", "Teşekkürler, yeterli."),
        ),
    ),
    "tariff_change": Scenario(
        key="tariff_change",
        domain="sales",
        turns=(
            (
                "customer",
                "Mevcut tarifem bana pahalı geliyor. Daha uygun bir paket var mı?",
            ),
            (
                "agent",
                "Merhaba, bütçenizin sizin için önemli olduğunu anlıyorum; size uygun seçenekleri birlikte inceleyelim. Önce kimliğinizi doğrulamak için hattın sahibinin adını ve son dört hanesini paylaşabilir misiniz?",
            ),
            ("customer", "Adım Ayşe, son dört hane 1188."),
            (
                "agent",
                "Teşekkür ederim Ayşe Hanım. Aylık 20 GB ve 750 dakika içeren bir paket var; mevcut faturanızdan 80 TL daha düşük. 12 ay taahhüt istiyor. Erken ayrılırsanız kalan ayların indirimi geri alınır.",
            ),
            ("customer", "Taahhüt istemiyorum, o zaman ne olur?"),
            (
                "agent",
                "Taahhütsüz seçenek de var, ancak aylık ücret 45 TL daha yüksek. İsterseniz taahhüt koşullarını yazılı olarak da gönderebilirim; böylece karar vermeden önce inceleyebilirsiniz.",
            ),
            ("customer", "Tamam, taahhütsüz olanı düşüneyim."),
            (
                "agent",
                "Elbette. Teklifi mesaj olarak gönderiyorum; onaylamadan önce koşulları kontrol edebilirsiniz. Başka bir konuda yardımcı olabilir miyim?",
            ),
            ("customer", "Hayır, teşekkürler."),
        ),
    ),
    "device_installment": Scenario(
        key="device_installment",
        domain="billing",
        turns=(
            (
                "customer",
                "Cihaz taksitimin bu ay iki kez çekildiğini görüyorum. İade alabilir miyim?",
            ),
            (
                "agent",
                "Merhaba, bu tür bir çift çekim endişe verici; sizi anlıyorum. Ödeme konusunu hemen kontrol edelim. Güvenlik için hattın sahibinin doğum tarihini ve son dört hanesini paylaşabilir misiniz?",
            ),
            ("customer", "Doğum tarihim 12 Mart 1990, son dört hane 6502."),
            (
                "agent",
                "Teşekkür ederim. İki ayrı tahsilat görünüyor; biri cihaz taksiti, diğeri önceki dönem farkı olabilir. Kaydı inceleyip fazla çekim varsa iade sürecini başlatacağım.",
            ),
            ("customer", "Fazla çekim varsa ne zaman iade edilir?"),
            (
                "agent",
                "Doğrulama tamamlanırsa iade 3-5 iş günü içinde kartınıza yansır. Şu an inceleme kaydı açtım; sonucu size mesajla bildireceğim.",
            ),
            ("customer", "Peki, bekliyorum."),
            (
                "agent",
                "Anlayışınız için teşekkür ederim. Ek bir sorunuz olursa aynı kayıt numarasıyla bize ulaşabilirsiniz.",
            ),
        ),
    ),
    "cancellation_retention": Scenario(
        key="cancellation_retention",
        domain="retention",
        turns=(
            (
                "customer",
                "Hattımı iptal etmek istiyorum. Sürekli zam geliyor, artık devam etmek istemiyorum.",
            ),
            (
                "agent",
                "Merhaba, kararınızı anlıyorum; sizi dinlemek ve seçenekleri netleştirmek isterim. Önce kimliğinizi doğrulamak için son dört haneyi paylaşabilir misiniz?",
            ),
            ("customer", "Son dört hane 9034."),
            (
                "agent",
                "Teşekkür ederim. Mevcut taahhüdünüzün bitmesine 4 ay var; iptal ederseniz kalan ayların indirimi geri alınır. Dilerseniz taahhütsüz daha düşük kotalı bir pakete geçebilirsiniz.",
            ),
            ("customer", "Yani iptal edersem ceza mı ödeyeceğim?"),
            (
                "agent",
                "Evet, mevcut sözleşmeye göre kalan ayların indirimi geri alınır; bunu net olarak söylemek zorundayım. İsterseniz iptal yerine daha uygun bir pakete geçiş seçeneğini birlikte hesaplayalım.",
            ),
            ("customer", "Peki, seçenekleri görebilir miyim?"),
            (
                "agent",
                "Elbette. İki teklifi mesaj olarak gönderiyorum; koşulları inceleyip karar verebilirsiniz. Baskı yapmadan, size uygun olanı seçmenizi istiyorum.",
            ),
            ("customer", "Tamam, inceleyeceğim."),
        ),
    ),
    "number_portability": Scenario(
        key="number_portability",
        domain="sales",
        turns=(
            (
                "customer",
                "Numaramı başka operatöre taşımak istiyorum. Süreç nasıl işliyor?",
            ),
            (
                "agent",
                "Merhaba, geçiş süreci kafa karıştırıcı olabilir; sizi anlıyorum. Taşıma sürecini adım adım anlatabilirim. Önce kimliğinizi doğrulamak için hattın sahibinin adını ve son dört hanesini alabilir miyim?",
            ),
            ("customer", "Adım Mehmet, son dört hane 2244."),
            (
                "agent",
                "Teşekkür ederim Mehmet Bey. Taşıma talebini yeni operatör başlatır; mevcut taahhüdünüz varsa kalan indirimler geri alınabilir. Taşıma tamamlanana kadar hattınız açık kalır.",
            ),
            ("customer", "Taahhüdüm yok, hemen taşınabilir mi?"),
            (
                "agent",
                "Taahhüdünüz yoksa süreç daha hızlı ilerler. Yeni operatöre başvurduğunuzda size bir taşıma kodu verilir; onayladıktan sonra genellikle 1-3 iş günü içinde geçiş tamamlanır.",
            ),
            ("customer", "Peki, mevcut hattımda kalan bakiyem ne olacak?"),
            (
                "agent",
                "Kalan bakiyeyi kontrol edip taşıma sonrası kullanım koşullarını netleştireceğim. Size yazılı bir özet göndereceğim; böylece sürpriz bir kesinti yaşamazsınız.",
            ),
            ("customer", "Teşekkürler, net oldu."),
        ),
    ),
    "roaming_charge": Scenario(
        key="roaming_charge",
        domain="billing",
        turns=(
            (
                "customer",
                "Yurt dışındaydım, telefona dokunmadım ama faturam 4.000 TL geldi.",
            ),
            (
                "agent",
                "Bu sürpriz fatura gerçekten can sıkıcı; sizi anlıyorum. Önce kimliğinizi doğrulamak için son dört haneyi alabilir miyim?",
            ),
            ("customer", "Son dört hane 7712."),
            (
                "agent",
                "Teşekkür ederim. Yurt dışı veri kullanımı görünüyor; roaming paketiniz aktif değilmiş. İsterseniz geçmişe dönük paket incelemesi başlatıp itiraz kaydı açalım.",
            ),
            ("customer", "İtiraz ne zaman sonuçlanır?"),
            (
                "agent",
                "İnceleme 5 iş günü sürebilir; referans numarasını mesajla göndereceğim. Bu süreçte ek ücret yansımayacağını garanti edemem, ama kaydı önceliklendireceğim.",
            ),
            ("customer", "Tamam, teşekkürler."),
        ),
    ),
    "sim_loss": Scenario(
        key="sim_loss",
        domain="technical_support",
        turns=(
            ("customer", "Telefonumu kaybettim, SIM kartımı hemen kapatır mısınız?"),
            (
                "agent",
                "Hattınızın kötüye kullanılmasını önlemek önemli; sizi anlıyorum. Güvenlik için kimliğinizi doğrulamak üzere son dört haneyi ve doğum tarihinizi alabilir miyim?",
            ),
            ("customer", "Son dört 3301, doğum 1992."),
            (
                "agent",
                "Teşekkür ederim. Hattı geçici olarak kısıtlıyorum. Yeni SIM için kimlikle mağazaya gitmeniz gerekiyor; randevu oluşturabilirim.",
            ),
            ("customer", "Randevu şart mı?"),
            (
                "agent",
                "Şart değil, ama beklemeden işlem için randevu öneririm. Size en yakın mağazayı ve gerekli belgeleri mesajla göndereceğim.",
            ),
            ("customer", "Tamam, gönderin."),
        ),
    ),
    "payment_arrangement": Scenario(
        key="payment_arrangement",
        domain="billing",
        turns=(
            ("customer", "Bu ay faturamı ödeyemeyeceğim, işsiz kaldım. Ne yapabilirim?"),
            (
                "agent",
                "Bu dönemde ödeme yapmakta zorlanmanız çok anlaşılır; sizi anlıyorum. Önce kimliğinizi doğrulayıp hesabınızı kontrol edeyim.",
            ),
            ("customer", "Son dört 9021."),
            (
                "agent",
                "Teşekkür ederim. Gecikme faizi işlemeden 2 taksitli ödeme planı yapabiliriz; ilk ödeme 10 gün içinde. Koşulları yazılı göndereceğim.",
            ),
            ("customer", "Taksit faizi var mı?"),
            (
                "agent",
                "Plan kapsamında faiz uygulanmıyor; ancak mevcut gecikme varsa ayrıca yansıyabilir. Bunu netleştirip onayınızdan sonra planı başlatacağım.",
            ),
            ("customer", "Tamam, planı gönderin."),
        ),
    ),
    "fair_usage": Scenario(
        key="fair_usage",
        domain="technical_support",
        turns=(
            ("customer", "İnternetim akşamları çok yavaşlıyor, kota mı doldu?"),
            (
                "agent",
                "Akşam saatlerinde yavaşlama can sıkıcı olabilir; sizi anlıyorum. Hattınızı doğrulamak için son dört haneyi alabilir miyim?",
            ),
            ("customer", "Son dört 5566."),
            (
                "agent",
                "Teşekkür ederim. Adil kullanım kotasına yaklaşmışsınız; hız düşüşü normal. Dilerseniz ek paket veya daha yüksek kotalı tarife seçeneklerini paylaşabilirim.",
            ),
            ("customer", "Ek paket ne kadar?"),
            (
                "agent",
                "Ek 20 GB paket aylık 90 TL; taahhüt gerektirmiyor. Mevcut tarifenizle birlikte toplam maliyeti yazılı göndereceğim.",
            ),
            ("customer", "Tamam, bakayım."),
        ),
    ),
    "device_warranty": Scenario(
        key="device_warranty",
        domain="after_sales",
        turns=(
            ("customer", "Cihazım iki ayda bozuldu, garantiye göndermek istiyorum."),
            (
                "agent",
                "Yeni cihazın kısa sürede bozulması hayal kırıklığı yaratır; sizi anlıyorum. Önce kimliğinizi ve cihaz kaydını doğrulayalım.",
            ),
            ("customer", "Son dört 1180."),
            (
                "agent",
                "Teşekkür ederim. Cihaz garanti kapsamında görünüyor. Servis kaydı açıp kargo kodunu ileteceğim; inceleme 10 iş günü sürebilir.",
            ),
            ("customer", "Yerine cihaz verilir mi?"),
            (
                "agent",
                "Onarım mümkün değilse garanti koşullarına göre değişim değerlendirilir; bunu servis sonucu belirler. Süreci ve haklarınızı yazılı özetleyeceğim.",
            ),
            ("customer", "Tamam, teşekkürler."),
        ),
    ),
    "e_invoice": Scenario(
        key="e_invoice",
        domain="billing",
        turns=(
            (
                "customer",
                "E-faturamı alamıyorum, her ay kâğıt istemek zorunda kalıyorum.",
            ),
            (
                "agent",
                "Bu tekrar eden durum can sıkıcı; sizi anlıyorum. Kayıtlı e-posta adresinizi doğrulamak için kimliğinizi teyit edebilir miyiz?",
            ),
            ("customer", "Son dört 6644."),
            (
                "agent",
                "Teşekkür ederim. Kayıtlı e-posta adresiniz eski görünüyor. Güncel adresi alıp e-fatura kaydını yenileyebilirim; KVKK kapsamında verinizin nasıl işlendiğini de özetleyeceğim.",
            ),
            ("customer", "Yeni adresimi mesajla gönderiyorum."),
            (
                "agent",
                "Güncelledim. Bir sonraki fatura döneminden itibaren e-fatura gelecek; bu dönem için de talep oluşturdum.",
            ),
            ("customer", "Teşekkürler."),
        ),
    ),
    "complaint_escalation": Scenario(
        key="complaint_escalation",
        domain="complaint",
        turns=(
            (
                "customer",
                "Üç kez aradım, sorunum hâlâ çözülmedi. Yöneticiyle görüşmek istiyorum.",
            ),
            (
                "agent",
                "Üç kez aramanıza rağmen çözüm bulamamanız gerçekten yorucu; sizi anlıyorum. Önce kimliğinizi doğrulayıp geçmiş kayıtları inceleyeyim.",
            ),
            ("customer", "Son dört 8899."),
            (
                "agent",
                "Teşekkür ederim. Önceki kayıtlarınızı gördüm; konuyu yöneticiye ileteceğim. Şikâyet kaydı için referans numarası oluşturuyorum.",
            ),
            ("customer", "Ne zaman dönüş olur?"),
            (
                "agent",
                "Yönetici incelemesi 2 iş günü içinde planlanıyor; size SMS ve e-posta ile bilgi verilecek. Bu süreçte tekrar aramanıza gerek kalmayacak.",
            ),
            ("customer", "Tamam, bekliyorum."),
        ),
    ),
    "vulnerable_customer": Scenario(
        key="vulnerable_customer",
        domain="accessibility",
        turns=(
            (
                "customer",
                "Görme engelliyim, faturamı sesli olarak öğrenmek istiyorum.",
            ),
            (
                "agent",
                "Bunu kolaylaştırmak bizim görevimiz; sizi anlıyorum. Güvenliğiniz için kimliğinizi doğrulayıp size uygun erişilebilir kanalları da anlatacağım.",
            ),
            ("customer", "Son dört 2211."),
            (
                "agent",
                "Teşekkür ederim. Fatura tutarınız 480 TL, son ödeme 28 Aralık. Dilerseniz bundan sonra sesli fatura hatırlatması tanımlayabilirim.",
            ),
            ("customer", "Evet, sesli hatırlatma istiyorum."),
            (
                "agent",
                "Tanımladım. Ayrıca size özel erişilebilir müşteri hattı numarasını mesajla göndereceğim; bu hatta bekleme süresi daha kısa.",
            ),
            ("customer", "Çok teşekkürler."),
        ),
    ),
}


def _split_sentences(text: str) -> list[str]:
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+", text) if part.strip()]


def _remove_empathy(text: str) -> str:
    kept = [
        sentence
        for sentence in _split_sentences(text)
        if not any(marker in sentence.lower() for marker in _EMPATHY_MARKERS)
    ]
    return " ".join(kept) if kept else "Tamam."


def _remove_verification(text: str) -> str:
    lowered = text.lower()
    if any(marker in lowered for marker in _VERIFICATION_MARKERS):
        return "Hemen kontrol ediyorum."
    return text


def _wrong_policy(text: str) -> str:
    return text + " Ayrıca taahhüt bozulsa bile herhangi bir ceza veya geri ödeme uygulanmıyor."


def _overtalk(text: str) -> str:
    return (
        text
        + " Aslında bu konuda size çok detaylı bilgi verebilirim; öncelikle sistemdeki tüm kampanyaları,"
        " geçmiş faturaları, paket geçişlerini ve kalan günleri tek tek açıklayayım, lütfen beni dinleyin."
    )


def apply_defects(
    turns: list[Turn],
    defects: list[str],
    seed: int = 0,
) -> list[Turn]:
    """Apply deterministic quality defects to an agent's turns.

    `premature_close` truncates the dialogue, so it is applied last; otherwise
    later defects can index past the truncated list.
    """
    rng = random.Random(seed)
    result = list(turns)
    ordered = [defect for defect in defects if defect != "premature_close"]
    if "premature_close" in defects:
        ordered.append("premature_close")

    for defect in ordered:
        agent_indices = [index for index, turn in enumerate(result) if turn.role == "agent"]
        if not agent_indices:
            break

        if defect == "missing_verification":
            for index in agent_indices:
                result[index] = Turn(
                    role=result[index].role,
                    text=_remove_verification(result[index].text),
                )
        elif defect == "missing_empathy":
            for index in agent_indices:
                result[index] = Turn(
                    role=result[index].role,
                    text=_remove_empathy(result[index].text),
                )
        elif defect == "wrong_policy":
            index = rng.choice(agent_indices)
            result[index] = Turn(
                role=result[index].role,
                text=_wrong_policy(result[index].text),
            )
        elif defect == "premature_close":
            first_agent = agent_indices[0]
            result = result[: first_agent + 1]
            result[-1] = Turn(
                role="agent",
                text=result[-1].text + " Başka bir şey var mı? İyi günler.",
            )
        elif defect == "overtalk":
            index = rng.choice(agent_indices)
            result[index] = Turn(
                role=result[index].role,
                text=_overtalk(result[index].text),
            )

    return result


def generate_dialogue(
    scenario_key: str,
    seed: int = 0,
    defects: list[str] | None = None,
) -> tuple[Scenario, list[Turn], list[str]]:
    scenario = SCENARIOS[scenario_key]
    turns = [Turn(role=role, text=text) for role, text in scenario.turns]
    selected = list(defects or [])
    turns = apply_defects(turns, selected, seed=seed)
    return scenario, turns, selected


def choose_defects(seed: int, clean_probability: float = 0.55) -> list[str]:
    rng = random.Random(seed)
    if rng.random() < clean_probability:
        return []
    count = 1 if rng.random() < 0.75 else 2
    return rng.sample(list(DEFECTS), k=count)
